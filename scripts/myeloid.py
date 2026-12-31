"""My12c: reclassify only Myeloid cells, using whole-donor validation."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.special import log_expit, softmax
from sklearn.linear_model import SGDClassifier

if __package__:
    from .annotation import HOLD, load_counts, proc, thin_reference, weights
else:
    from annotation import HOLD, load_counts, proc, thin_reference, weights

SEED = 181214
AMBIGUOUS = "Ambiguous (TAMs)"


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


def predict(clf, x, contrast):
    raw = clf.decision_function(x)
    out = {}
    for route, logits in [("my12_raw", raw), ("my12_shift", raw - clf.coef_ @ contrast)]:
        # Equivalent to row-normalized sigmoid scores, including for large negative logits.
        scores = softmax(log_expit(logits.astype(float)), axis=1)
        first, second = np.argsort(-logits, axis=1, kind="stable")[:, :2].T
        idx = np.arange(len(first))
        out[route] = clf.classes_[first]
        out[route + "_runner_up"] = clf.classes_[second]
        out[route + "_score"] = scores[idx, first]
        out[route + "_margin"] = scores[idx, first] - scores[idx, second]
    return pd.DataFrame(out)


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


def revise(calls, predictions, passed):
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
    result["hd40_cell_subtype"] = result.cell_subtype.where(my)
    result.loc[my, "cell_subtype"] = shift.to_numpy()
    result.loc[my, "strict_fine"] = valid.to_numpy()
    result.loc[my, "recommended_resolution"] = np.select(
        [eligible, d.type_supported], ["subtype", "broad"], default="review")
    result.loc[my, "reportable_subtype"] = shift.where(eligible).to_numpy()
    m["my12_label"] = shift
    m["my12_evidence"] = np.select(
        [shift.eq(AMBIGUOUS), eligible], ["reference_ambiguous", "supported_named"],
        default="review_named")
    m.index = result.index[my]
    if "annotation_granular" in result:
        result["annotation_granular"] = result.cell_subtype
    return result.join(m)


def run(query, calls, reference, calibration=None):
    cells, genes, counts = load_counts(query)
    labels = pd.read_table(calls, dtype={"cell_uid": str, "patient_id": str, "reportable_subtype": str},
                           keep_default_na=False, na_values={"reportable_subtype": [""]})
    if (not labels.cell_uid.is_unique or set(labels.cell_uid) != set(cells.cell_uid)
            or labels.cell_type.str.strip().eq("").any()
            or not labels[["stable_broad", "type_supported"]].isin([True, False]).all().all()):
        raise ValueError("Expected one complete annotation per query cell")
    labels = labels.set_index("cell_uid", drop=False).loc[cells.cell_uid].reset_index(drop=True)
    labels = labels.astype({"stable_broad": bool, "type_supported": bool})
    my = labels.cell_type.eq("Myeloid").to_numpy()
    if not my.any():
        return labels
    if "patient_id" not in labels or labels.loc[my, "patient_id"].str.strip().eq("").any():
        raise ValueError("Myeloid calls require patient_id for whole-donor validation")
    if "patient_id" in cells and not cells.patient_id.equals(labels.patient_id):
        raise ValueError("Query and calls have different donor assignments")
    hd = labels.loc[my].reset_index(drop=True)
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
    if (cols < 0).any() or not np.array_equal(genes.gene_symbol.values[cols], features.loc[panel, "gene_symbol"]):
        raise ValueError("Query is missing model genes or gene symbols disagree")
    q = counts[my][:, cols].tocsr()
    q.sort_indices()
    del counts
    if not np.array_equal(q.getnnz(1), hd.model_genes) or hd.model_genes.min() < 5:
        raise ValueError("Expected the same detected model genes as in the broad calls, with at least five")
    means = (pd.read_table(calibration, dtype={"patient_id": str}, keep_default_na=False) if calibration
             else calibration_means(hd, q, ref, raw, ids))
    pred, passed = evaluate(hd, q, ref, raw, ids, means)
    return revise(labels, pred, passed)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--query", type=Path, required=True, help="Original HD counts directory")
    parser.add_argument("--calls", type=Path, required=True, help="TSV from annotation.py")
    parser.add_argument("--reference", type=Path, required=True, help="Two-source 12-class nuclear reference")
    parser.add_argument("--calibration", type=Path, help="Frozen donor means TSV with platform, patient_id, n and gene IDs")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    run(args.query, args.calls, args.reference, args.calibration).to_csv(args.output, sep="\t", index=False, mode="x")
