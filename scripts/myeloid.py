"""My12c: score N6 counts with frozen linear models or train a separate reference."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.special import expit
from sklearn.linear_model import SGDClassifier

if __package__:
    from .annotation import HOLD, load_counts, proc, thin_reference, weights
else:
    from annotation import HOLD, load_counts, proc, thin_reference, weights

SEED = 181214
AMBIGUOUS = "Ambiguous (TAMs)"
PROGRAMS = ("IFN", "Inflammatory", "Proliferation", "Angiogenesis")


def fit(ref, raw, thin, omit):
    rows, matrices = [], []
    train = ref.patient_id.ne(omit).to_numpy()
    for mat in (raw, thin):
        keep = train & (mat.getnnz(1) >= 5)
        matrices.append(proc(mat[keep]))
        rows.append(ref.loc[keep])
    y = pd.concat(rows, ignore_index=True)
    if y.cell_subtype.nunique() != 12:
        raise ValueError("All 12 subtypes must remain trainable after holding out any donor")
    clf = SGDClassifier(loss="log_loss", alpha=.00045, learning_rate="optimal",
                        max_iter=24, tol=None, average=True, random_state=SEED)
    return clf.fit(sparse.vstack(matrices, format="csr"), y.cell_subtype.to_numpy(str),
                   sample_weight=weights(y, "cell_subtype", None))


def calibration_means(hd, query, ref, raw, genes):
    """Estimate new platform means if historical donor means are unavailable."""
    frames = []
    keep = ref.house.eq(1).to_numpy()
    sn = raw[keep]
    sn.data = np.random.default_rng(181218).binomial(sn.data, .2).astype("f")
    sn.eliminate_zeros()
    for platform, labels, mat in [("HD", hd, query), ("snRNA", ref.loc[keep], sn)]:
        x = proc(mat)
        for donor, idx in labels.groupby("patient_id").indices.items():
            if platform == "HD":
                idx = idx[mat.getnnz(1)[idx] >= 25]
            if len(idx) >= 50:
                row = pd.DataFrame(x[idx].mean(0), columns=genes)
                frames.append(row.assign(patient_id=donor, platform=platform, n=len(idx)))
    if not frames:
        raise ValueError("Too few cells for platform calibration")
    return pd.concat(frames, ignore_index=True)


def offset(means, genes, omit):
    """Rows are donor means, computed after pooling all strips per donor."""
    selected = means.loc[means.n.ge(50) & means.patient_id.ne(omit)]
    if (means.patient_id.isna().any() or means.patient_id.str.strip().eq("").any()
            or means.duplicated(["patient_id", "platform"]).any()
            or set(selected.platform) != {"HD", "snRNA"}
            or not np.isfinite(selected[genes].to_numpy()).all()):
        raise ValueError("Expected one finite mean per qualifying donor on each platform")
    avg = selected.groupby("platform")[genes].mean()
    return (avg.loc["HD"] - avg.loc["snRNA"]).to_numpy()


def scores(classes, raw, delta):
    out = {}
    for route, logits in [("my12_raw", raw), ("my12_shift", raw + delta)]:
        probability = expit(logits.astype(float))
        probability /= probability.sum(1, keepdims=True)
        if not np.isfinite(probability).all():
            raise ValueError("Invalid normalized sigmoid scores")
        first, second = np.argsort(-logits, axis=1, kind="stable")[:, :2].T
        idx = np.arange(len(first))
        out[route] = classes[first]
        out[route + "_runner_up"] = classes[second]
        out[route + "_score"] = probability[idx, first]
        out[route + "_margin"] = probability[idx, first] - probability[idx, second]
    return pd.DataFrame(out)


def predict(clf, x, contrast):
    return scores(clf.classes_, clf.decision_function(x), -clf.coef_ @ contrast)


def load_linear(path):
    with np.load(path, allow_pickle=False) as archive:
        genes, classes, coef, bias, shift = (
            archive[key] for key in ("genes", "classes", "coef", "intercept", "offset"))
    if (genes.ndim != 1 or not len(genes) or not pd.Index(genes).is_unique
            or classes.shape != (12,) or len(set(classes)) != 12 or AMBIGUOUS not in classes
            or coef.shape != (12, len(genes)) or bias.shape != (12,) or shift.shape != genes.shape
            or not all(np.isfinite(x).all() for x in (coef, bias, shift))):
        raise ValueError("Invalid frozen My12 model")
    return genes, classes, coef, bias, shift


def eligibility(path, classes):
    """Frozen pooled, depth-matched validation results, one row per source and class."""
    table = pd.read_table(path)
    if (set(table.source) != {"inhouse", "space"} or set(table.label) != set(classes)
            or table.duplicated(["source", "label"]).any() or len(table) != 2 * len(classes)
            or ("depth" in table and not table.depth.eq("thin").all())
            or ("donor" in table and not table.donor.eq("pooled").all())):
        raise ValueError("Expected both pooled thin validation sources per class")
    good = table.n.ge(50) & table.donors.ge(3) & table.f1.between(.5, 1)
    if "eligible" in table and not table.eligible.eq(good).all():
        raise ValueError("Frozen eligibility flags disagree with validation metrics")
    ok = good.groupby(table.label).all()
    return set(ok[ok].index) - {AMBIGUOUS}


def replay(directory, model, hd, query):
    """The N6 query does not determine training depth, shift or class eligibility."""
    genes, classes, coef, bias, shift = model
    x = proc(query)
    calls = scores(classes, x @ coef.T + bias, -coef @ shift)
    folds = {}
    for path in (directory / "omit").glob("*/manifest.json"):
        record = json.loads(path.read_text())
        donor = record["omitted"]
        if donor in folds or record.get("verified_training") is not True:
            raise ValueError("Unverified or duplicate omitted donor")
        folds[donor] = path.with_name("linear.npz")
    for donor, rows in hd.groupby("patient_id").indices.items():
        if donor not in folds:
            raise ValueError("Missing myeloid model for a held-out donor")
        ids, labels, w, b, offset = load_linear(folds[donor])
        if not np.array_equal(ids, genes) or not np.array_equal(labels, classes):
            raise ValueError("Held-out model differs in feature or class order")
        logits = x[rows] @ w.T + b
        calls.loc[rows, "my12_omit_raw"] = labels[logits.argmax(1)]
        calls.loc[rows, "my12_omit_shift"] = labels[(logits - w @ offset).argmax(1)]
    return calls, eligibility(directory / "eligibility.tsv", classes)


def program_scores(path, raw, gene_ids, panel):
    """Scores use off-panel genes and the whole-transcriptome UMI denominator."""
    table = pd.read_table(path, dtype={"ensembl": str})
    if not table.used.isin([0, 1]).all():
        raise ValueError("Expected a binary used column")
    used = table.loc[table.used.astype(bool)]
    flags = used.columns.intersection(["model", "hd_panel", "v9"])
    if (set(used.score) != set(PROGRAMS)
            or used.duplicated(["score", "ensembl"]).any() or used.ensembl.isin(panel).any()
            or not used[flags].eq(False).all().all()):
        raise ValueError("Expected four off-panel RNA programs with unique genes per score")
    result = {}
    total = raw.sum(1).A1
    for name, group in used.groupby("score"):
        cols = pd.Index(gene_ids).get_indexer(group.ensembl)
        if (cols < 0).any():
            raise ValueError("Program gene missing from query")
        result["my12_" + name] = np.log1p(10000. * raw[:, cols].sum(1).A1 / total)
    return pd.DataFrame(result)


def validated(ref, predicted):
    """Pool donor-held-out, depth-matched predictions separately by source."""
    passed = set(ref.cell_subtype.unique()) - {AMBIGUOUS}
    for house in (0, 1):
        source = ref.house.eq(house)
        for label in list(passed):
            truth = source & ref.cell_subtype.eq(label)
            called = source & (predicted == label)
            n = truth.sum()
            if (n < 50 or ref.loc[truth, "patient_id"].nunique() < 3
                    or 2 * (truth & called).sum() / (n + called.sum()) < .5):
                passed.remove(label)
    return passed


def evaluate(hd, query, ref, raw, genes, means):
    """Exclude the complete donor from fitting, target depths and offset per fold."""
    depth = query.sum(1).A1
    x = proc(query)
    contrast = offset(means, genes, None)
    model = fit(ref, raw, thin_reference(raw, depth, SEED, 3000), None)
    calls = predict(model, x, contrast)
    held = np.full(len(ref), "Insufficient", dtype=object)
    for donor in pd.unique(pd.concat([ref.patient_id, hd.patient_id])):
        selected = hd.patient_id.eq(donor).to_numpy()
        thin = thin_reference(raw, depth[~selected], SEED, 3000)
        model = fit(ref, raw, thin, donor)
        # No HD offset for held-out single nuclei. Low-depth misses remain in the denominator.
        test = ref.patient_id.eq(donor).to_numpy() & (thin.getnnz(1) >= 5)
        if test.any():
            held[test] = model.predict(proc(thin[test]))
        if selected.any():
            pred = predict(model, x[selected], offset(means, genes, donor))
            calls.loc[selected, "my12_omit_shift"] = pred.my12_shift.to_numpy()
            calls.loc[selected, "my12_omit_raw"] = pred.my12_raw.to_numpy()
    return calls, validated(ref, held)


def comparison(d, public):
    levels = ["cell_type", "gbmspace_coarse", "cell_subtype"]
    different = [d[key].ne(d["space_" + key]).fillna(False) for key in levels]
    return np.select([d.source.ne("expression"), ~d.cell_subtype.isin(public), *different],
                     ["unclassified", "no_reference", "different_type", "different_coarse",
                      "different_subtype"], default="same_subtype")


def revise(calls, predictions, passed, public=None):
    """Keep all broad calls fixed. Ambiguous is a reference class, never reportable."""
    result = calls.copy()
    my = result.cell_type.eq("Myeloid")
    d = result.loc[my].reset_index(drop=True)
    m = predictions.reset_index(drop=True)
    if len(m) != len(d):
        raise ValueError("Myeloid prediction count differs from input")
    shift = m.my12_shift
    valid = (d.stable_broad & d.model_genes.ge(25) & m.my12_shift_margin.ge(.1)
             & shift.eq(m.my12_raw) & shift.eq(m.my12_omit_shift)
             & shift.isin(passed) & shift.ne(AMBIGUOUS))
    eligible = valid & d.type_supported
    if public is not None:
        result["space_comparison"] = comparison(result, public)
    for name in ("cell_subtype", "recommended_resolution", "reportable_subtype", "space_comparison"):
        if name in result:
            result["hd40_" + name] = result[name].where(my)
    result["hd40_strict_fine"] = result.strict_fine
    result.loc[my, "cell_subtype"] = shift.to_numpy()
    result.loc[my, "strict_fine"] = valid.to_numpy()
    result.loc[my, "recommended_resolution"] = np.select(
        [eligible, d.type_supported], ["subtype", "broad"], default="review")
    result.loc[my, "reportable_subtype"] = shift.where(eligible).to_numpy()
    m["my12_label"] = shift
    m["my12_reportable"] = shift.where(eligible)
    m["my12_evidence"] = np.select(
        [shift.eq(AMBIGUOUS), eligible], ["reference_ambiguous", "supported_named"],
        default="review_named")
    m.index = result.index[my]
    result["annotation_granular"] = result.cell_subtype
    if public is not None:
        result["space_comparison"] = comparison(result, public)
    elif "space_comparison" in result:
        result.loc[my, "space_comparison"] = pd.NA
    return result.join(m)


def run(query, calls, reference=None, calibration=None, *, frozen=None, programs=None, hierarchy=None):
    if (reference is None) == (frozen is None) or (frozen and calibration):
        raise ValueError("Choose frozen models or a training reference with optional calibration")
    cells, genes, counts = load_counts(query)
    ids = "cell_uid patient patient_id capture strip specimen reportable_subtype".split()
    labels = pd.read_table(calls, dtype=dict.fromkeys(ids, str), low_memory=False,
                           keep_default_na=False, na_values={"reportable_subtype": [""]})
    if (not labels.cell_uid.is_unique or set(labels.cell_uid) != set(cells.cell_uid)
            or labels.cell_type.str.strip().eq("").any()
            or not labels[["stable_broad", "type_supported"]].isin([True, False]).all().all()):
        raise ValueError("Expected one complete annotation per query cell")
    labels = labels.set_index("cell_uid", drop=False).loc[cells.cell_uid].reset_index(drop=True)
    labels = labels.astype({"stable_broad": bool, "type_supported": bool})
    my = labels.cell_type.eq("Myeloid").to_numpy()
    if "gbmspace_coarse" in labels:
        labels["malignant_state"] = labels.gbmspace_coarse.where(labels.cell_type.eq("Malignant"))
    public = None
    if hierarchy:
        tree = pd.read_table(hierarchy).set_index("cell_subtype")
        if not tree.index.is_unique or not tree.space_reference_n.ge(0).all():
            raise ValueError("Expected unique subtypes with nonnegative public reference counts")
        if not {"space_cell_type", "space_gbmspace_coarse", "space_cell_subtype"} <= set(labels):
            raise ValueError("Hierarchy comparison requires the three space reference calls")
        public = tree.index[tree.space_reference_n.gt(0)]
    if not my.any():
        # Keep the same schema when a capture has no Myeloid cells.
        fields = ["raw", "shift", "omit_raw", "omit_shift", "label", "evidence", "reportable"]
        fields.extend(f"{route}_{suffix}" for route in ("raw", "shift")
                      for suffix in ("score", "margin", "runner_up"))
        if programs:
            fields.extend(PROGRAMS)
        for field in fields:
            labels["my12_" + field] = np.nan
        if public is not None:
            labels["space_comparison"] = comparison(labels, public)
        for key in ("cell_subtype", "recommended_resolution", "reportable_subtype", "space_comparison"):
            if key in labels:
                labels["hd40_" + key] = np.nan
        labels["hd40_strict_fine"] = labels.strict_fine
        return labels
    if "patient_id" not in labels or labels.loc[my, "patient_id"].str.strip().eq("").any():
        raise ValueError("Myeloid calls require patient_id for whole-donor validation")
    if "patient_id" in cells and not cells.patient_id.equals(labels.patient_id):
        raise ValueError("Query and calls have different donor assignments")
    hd = labels.loc[my].reset_index(drop=True)
    if frozen:
        frozen = Path(frozen)
        model = load_linear(frozen / "linear.npz")
        ids = model[0]
    else:
        ref, features, raw = load_counts(reference)
        rows = ref.cell_type.eq("Myeloid").to_numpy()
        panel = ~features.gene_symbol.isin(HOLD)
        ids = features.loc[panel, "gene_id"].tolist()
        ref = ref.loc[rows].reset_index(drop=True)
        raw = raw[rows][:, panel.to_numpy()].tocsr()
        if (ref.patient_id.str.strip().eq("").any() or ref.cell_subtype.str.strip().eq("").any()
                or set(ref.house) != {0, 1} or ref.groupby("patient_id").house.nunique().max() != 1
                or AMBIGUOUS not in set(ref.cell_subtype) or ref.cell_subtype.nunique() != 12
                or hd.patient_id.isna().any() or hd.patient_id.nunique() < 2
                or set(hd.patient_id) & set(ref.loc[ref.house.eq(0), "patient_id"])):
            raise ValueError("Need distinct reference cohorts, 12 myeloid labels and at least two HD donors")
    cols = pd.Index(genes.gene_id).get_indexer(ids)
    if ((cols < 0).any() or (not frozen and not np.array_equal(
            genes.gene_symbol.values[cols], features.loc[panel, "gene_symbol"]))):
        raise ValueError("Query is missing model genes or gene symbols disagree")
    my_counts = counts[my]
    if "total_umi" in hd and not np.array_equal(my_counts.sum(1).A1, hd.total_umi):
        raise ValueError("Myeloid totals differ from query")
    q = my_counts[:, cols].tocsr()
    q.sort_indices()
    del counts
    if not np.array_equal(q.getnnz(1), hd.model_genes) or hd.model_genes.min() < 5:
        raise ValueError("Expected the same detected model genes as in the broad calls, with at least five")
    if frozen:
        pred, passed = replay(frozen, model, hd, q)
    else:
        means = (pd.read_table(calibration, dtype={"patient_id": str}, keep_default_na=False)
                 if calibration else calibration_means(hd, q, ref, raw, ids))
        pred, passed = evaluate(hd, q, ref, raw, ids, means)
    if programs:
        pred = pred.join(program_scores(programs, my_counts, genes.gene_id, ids))
    return revise(labels, pred, passed, public)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--query", type=Path, required=True, help="Original HD counts directory")
    parser.add_argument("--calls", type=Path, required=True, help="TSV from annotation.py")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--frozen", type=Path, help="N6 model directory with linear.npz, omit/ and eligibility.tsv")
    mode.add_argument("--reference", type=Path, help="Train separately on a two-source nuclear reference")
    parser.add_argument("--programs", type=Path, help="Off-panel program genes TSV")
    parser.add_argument("--hierarchy", type=Path, help="Subtype table with space_reference_n for comparison")
    parser.add_argument("--calibration", type=Path, help="Frozen donor means TSV with platform, patient_id, n and gene IDs")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.frozen and args.calibration:
        parser.error("--calibration is for --reference only")
    result = run(args.query, args.calls, args.reference, args.calibration, frozen=args.frozen,
                 programs=args.programs, hierarchy=args.hierarchy)
    result.to_csv(args.output, sep="\t", index=False, mode="x")
