"""Classify N6 counts with frozen models or fit an independent reference.

Both query and training directories contain cells.tsv (cell_uid), genes.tsv
(gene_id, gene_symbol) and counts.npz (cell x gene CSR, raw integer UMI).
Use --frozen for N6 replay. See Frozen and save_model for the bundle layout.
Use --reference only for a new fit. Supply prepared training rows with
patient_id, house (1 in-house, 0 public), cell_type, gbmspace_coarse and
cell_subtype. Query personal_weight defaults to zero for independent fits.
Use globally distinct donor identifiers, preserving leading zeros.

Pairing is a per-row decision independent of patient_id. Use a second pass
with --force-paired to compare a matched reference without renaming donors.
See annotation_rules.py for per-cell evidence and class check tables.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.linear_model import SGDClassifier
from sklearn.preprocessing import normalize

if __package__:
    from .annotation_rules import LEVELS, MARKERS, apply_rules
else:
    from annotation_rules import LEVELS, MARKERS, apply_rules

HOLD = set("C1QA TYROBP CD68 VWF PECAM1 RGS5 MOG MOBP MAG AQP4 ALDH1L1 CD3D SNAP25 PDGFRA EGFR MKI67".split())


def load_counts(folder):
    folder = Path(folder)
    ids = "cell_uid patient patient_id capture strip specimen".split()
    cells = pd.read_table(folder / "cells.tsv", dtype=dict.fromkeys(ids, str), keep_default_na=False)
    genes = pd.read_table(folder / "genes.tsv", dtype=str, keep_default_na=False)
    for frame, key in ((cells, "cell_uid"), (genes, "gene_id")):
        if frame.empty or not frame[key].is_unique or frame[key].str.strip().eq("").any():
            raise ValueError(f"Expected unique, nonempty {key} in {folder}")
    if genes.gene_symbol.str.strip().eq("").any():
        raise ValueError("Missing gene symbols")
    raw = sparse.csr_matrix(sparse.load_npz(folder / "counts.npz"))
    if raw.shape != (len(cells), len(genes)):
        raise ValueError(f"Count dimensions disagree with metadata in {folder}")
    if raw.dtype.kind not in "iu" or (raw.data < 0).any():
        raise ValueError("Expected nonnegative integer UMI counts")
    raw.check_format(full_check=True)
    raw.sum_duplicates()
    raw.eliminate_zeros()
    raw.sort_indices()
    return cells, genes, raw


def proc(x):
    """Transform a count matrix after exclusion of validation markers."""
    x = x.astype("f")
    x.data = np.sqrt(x.data)
    return normalize(x) * 8


def thin_reference(raw, target, seed, batch_size):
    """Augment with one binomial draw at empirical query panel depths."""
    rng = np.random.default_rng(seed)
    rate = np.minimum(1, rng.choice(target, raw.shape[0]) / np.maximum(1, raw.sum(1).A1))
    thin = raw.copy()
    for first in range(0, raw.shape[0], batch_size):
        last = min(first + batch_size, raw.shape[0])
        s = slice(raw.indptr[first], raw.indptr[last])
        p = np.repeat(rate[first:last], np.diff(raw.indptr[first:last + 1]))
        thin.data[s] = rng.binomial(raw.data[s], p)
    thin.eliminate_zeros()
    return thin


def training_data(raw, obs, use, target):
    thin = thin_reference(raw, target, 181229, 4000)
    full, thin = proc(raw[:, use]), proc(thin[:, use])
    train = full.getnnz(1) >= 5
    augment = train & (thin.getnnz(1) >= 5)
    x = sparse.vstack([full[train], thin[augment]], format="csr")
    y = pd.concat([obs.loc[train], obs.loc[augment]], ignore_index=True)
    if set(y.cell_subtype) != set(obs.cell_subtype):
        raise ValueError("Some reference subtypes have no usable training cells")
    return x, y


def weights(d, level, matched):
    """Redistribute class mass across sources and then donors."""
    w = np.zeros(len(d))
    power = .60 if level == "cell_type" else .38
    classes = d.groupby(level).indices
    for idx in classes.values():
        h = d.iloc[idx]
        mass = len(idx) * np.clip((len(d) / (len(classes) * len(idx))) ** power, .35, 5)
        tumor = h.cell_type.iloc[0] == "Malignant"
        public_fraction = .25 if tumor else .50
        for house, rows in h.groupby("house").indices.items():
            a = h.iloc[rows]
            src = 1 - public_fraction if house else public_fraction
            if h.house.nunique() == 1:
                src = 1
            n = a.patient_id.value_counts()
            share = np.sqrt(n)
            share /= share.sum()
            if tumor and house and matched in n.index:
                size = n.loc[matched] / 2
                boost = .5 * size / (size + 500)
                share *= 1 - boost
                share.loc[matched] += boost
            w[idx[rows]] = mass * src * a.patient_id.map(share / n).to_numpy()
    return (w / w.mean()).astype("f")


def fit(x, y, matched=None):
    models = {}
    for i, level in enumerate(LEVELS):
        nodes = {"all": np.arange(len(y))} if not i else y.groupby(LEVELS[i - 1]).indices
        for parent, ix in nodes.items():
            t = y.iloc[ix]
            if matched is not None and i and t.cell_type.iloc[0] != "Malignant":
                continue
            labels, n = np.unique(t[level], return_counts=True)
            net = None
            if len(labels) > 1:
                net = SGDClassifier(loss="log_loss", alpha=.00045, learning_rate="optimal",
                                    max_iter=24, tol=None, average=True, random_state=1812 + i)
                net.fit(x[ix], t[level].to_numpy(str), sample_weight=weights(t, level, matched))
            models[i, parent] = labels, net, n
    return models


def save_model(path, model, genes, donors):
    """Export a trusted fitted hierarchy as arrays, with no executable objects.

    Keys are (level index, parent), values are (labels, estimator or None,
    per-label training counts). Supply the ordered post-exclusion gene IDs,
    complete set of training donor IDs and already shifted v29 intercepts.
    """
    data = dict(genes=np.asarray(list(genes), str), donors=np.asarray(sorted(set(donors)), str),
                levels=np.array([i for i, _ in model]), parents=np.array([p for _, p in model], str))
    for j, (labels, net, n) in enumerate(model.values()):
        data[f"labels_{j}"] = np.asarray(labels, str)
        data[f"n_{j}"] = np.asarray(n, dtype=np.int64)
        if net is not None:
            if not np.array_equal(labels, net.classes_) or net.loss != "log_loss":
                raise ValueError("Expected a logistic node in classifier class order")
            data[f"coef_{j}"] = net.coef_
            data[f"intercept_{j}"] = net.intercept_
    with Path(path).open("xb") as f:
        np.savez_compressed(f, **data)


def load_model(path, panel=None):
    """Read only numeric and Unicode arrays. Check node shapes before scoring."""
    def strings(a):
        if a.dtype.kind != "U" or a.ndim != 1 or not len(a) or np.any(np.char.strip(a) == ""):
            raise ValueError("Expected nonempty text identifiers")
        return a

    def names(a):
        a = strings(a)
        return np.where(a == "Malignant-like", "Malignant", a)

    result = {}
    with np.load(path, allow_pickle=False) as z:
        genes, donors = strings(z["genes"]), strings(z["donors"])
        if (len(set(genes)) != len(genes) or len(set(donors)) != len(donors)
                or (panel is not None and not np.array_equal(panel, genes))):
            raise ValueError("Duplicate IDs or inconsistent feature order")
        levels, parents = z["levels"], names(z["parents"])
        if levels.dtype.kind not in "iu" or levels.shape != parents.shape:
            raise ValueError("Invalid node table")
        for j, (level, parent) in enumerate(zip(levels, parents)):
            labels, n = names(z[f"labels_{j}"]), z[f"n_{j}"]
            if ((level, parent) in result or level not in range(3) or len(set(labels)) != len(labels)
                    or n.shape != labels.shape or n.dtype.kind not in "iu" or (n <= 0).any()):
                raise ValueError("Invalid hierarchy node")
            net = None
            if len(labels) > 1:
                rows = 1 if len(labels) == 2 else len(labels)
                coef, intercept = z[f"coef_{j}"], z[f"intercept_{j}"]
                if (coef.shape != (rows, len(genes)) or intercept.shape != (rows,)
                        or coef.dtype.kind != "f" or intercept.dtype.kind != "f"
                        or not np.isfinite(coef).all() or not np.isfinite(intercept).all()):
                    raise ValueError("Invalid linear coefficients")
                net = SGDClassifier(loss="log_loss")
                net.classes_, net.coef_, net.intercept_ = labels, coef, intercept
                net.n_features_in_ = len(genes)
            result[int(level), parent] = labels, net, n
    return result, genes, set(donors)


def hierarchy(model):
    rows = []
    for broad in model[0, "all"][0]:
        for coarse in model[1, broad][0]:
            for subtype in model[2, coarse][0]:
                rows.append((broad, coarse, subtype))
    return pd.DataFrame(rows, columns=LEVELS)


class Frozen:
    """One shared panel and three model files per matched donor."""
    def __init__(self, folder):
        self.folder = Path(folder)
        index = pd.read_table(self.folder / "models.tsv", dtype=str, keep_default_na=False)
        self.index = index.set_index(["role", "patient_id"])
        if not self.index.index.is_unique:
            raise ValueError("Duplicate model role and donor")
        self.donors = set(index.loc[index.role.eq("personal"), "patient_id"])
        required = {("pooled", ""), ("space", ""), ("v29", "")}
        required.update((r, p) for p in self.donors for r in ("personal", "omit", "v29_personal"))
        if "" in self.donors or set(self.index.index) != required:
            raise ValueError("Expected complete shared and per-donor models")
        self.shared, self.genes, self.training = load_model(self.path("pooled"))
        self.space, _, external = load_model(self.path("space"), self.genes)
        self.inside, _, internal = load_model(self.path("v29"), self.genes)
        if external & internal or not self.donors <= internal & self.training:
            raise ValueError("Inconsistent reference donor sets")
        self.external = external
        self.weights = {p: float(self.index.loc[("personal", p), "personal_weight"]) for p in self.donors}
        if not all(0 <= w <= 1 for w in self.weights.values()):
            raise ValueError("Expected frozen personal weights in [0,1]")

    def path(self, role, donor=""):
        name = self.index.loc[(role, donor), "file"]
        path = self.folder / name
        if Path(name).name != name or path.suffix != ".npz" or path.is_symlink():
            raise ValueError("Model files must be plain NPZ files inside the frozen directory")
        return path

    def paired(self, donor):
        local, _, a = load_model(self.path("personal", donor), self.genes)
        omit, _, b = load_model(self.path("omit", donor), self.genes)
        inside, _, c = load_model(self.path("v29_personal", donor), self.genes)
        if a != self.training or b != self.training - {donor} or c != {donor}:
            raise ValueError("Invalid donor inclusion or whole-donor omission")
        for key, (labels, _, _) in self.shared.items():
            i, parent = key
            if i and parent != "Malignant" and not (i == 2 and (1, "Malignant") in self.shared
                                                   and parent in self.shared[1, "Malignant"][0]):
                continue
            if key not in local or not np.array_equal(labels, local[key][0]):
                raise ValueError("Personalized model missing a required node")
        return local, omit, inside


def infer(model, x, personal=None, fraction=0., start=None, v29_local=None):
    """Blend probabilities *at each node*, then descend the selected branch."""
    out = {}
    parent = np.repeat("all" if start is None else start, x.shape[0])
    for i, level in enumerate(LEVELS):
        if start is not None and i == 0:
            continue
        pred = np.empty(len(parent), object)
        score = np.ones(len(parent), "f")
        margin = score.copy()
        if i == 0:
            out["mal_score"] = np.full(len(parent), np.nan, dtype="f")
        for key in np.unique(parent):
            rows = np.flatnonzero(parent == key)
            labels, net, _ = model[i, key]
            if net is None:
                pred[rows] = labels[0]
                continue
            post = net.predict_proba(x[rows])
            if fraction and (i, key) in personal:
                labs, local, _ = personal[i, key]
                if not np.array_equal(labels, labs):
                    raise ValueError("Mismatched classes at personalized node")
                post = (1 - fraction) * post + fraction * local.predict_proba(x[rows])
            # The historical internal comparator redistributes only matched mass.
            if v29_local and (i, key) in v29_local:
                labs, custom, counts = v29_local[i, key]
                if custom is not None:
                    ix = pd.Index(labels).get_indexer(labs)
                    if min(ix) < 0:
                        raise ValueError("Unknown v29 personal class")
                    sub = post[:, ix]
                    mass = sub.sum(1, keepdims=True)
                    blend = .25 * np.minimum(counts / 80, 1)
                    mix = sub + (custom.predict_proba(x[rows]) * mass - sub) * blend
                    post[:, ix] = mix * mass / np.maximum(mix.sum(1, keepdims=True), 1e-15)
            if i == 0 and "Malignant" in labels:
                out["mal_score"][rows] = post[:, labels == "Malignant"].ravel()
            pred[rows] = labels[post.argmax(1)]
            ordered = np.sort(post, axis=1)
            score[rows] = ordered[:, -1]
            margin[rows] = ordered[:, -1] - ordered[:, -2]
        out[level] = pred
        out[level + "_score"] = score
        out[level + "_margin"] = margin
        parent = pred
    return pd.DataFrame(out)


def predict(cells, x, train, obs, review, frozen=None):
    shared = frozen.shared if frozen else fit(train, obs)
    records = []
    for (donor, paired), rows in cells.groupby(["patient_id", "reference_used_paired"]).indices.items():
        u = x[rows]
        fraction = cells.personal_weight.iloc[rows[0]] if paired else 0.
        pooled = infer(shared, u)
        personal = omitted = result = pooled
        local, comparator = {}, None
        if paired:
            if frozen:
                local, omit_model, comparator = frozen.paired(donor)
            else:
                local = fit(train, obs, matched=donor)
                keep = obs.patient_id.ne(donor).to_numpy()
                if not keep.any():
                    raise ValueError("A matched donor requires an independent reference donor")
                omit_model = fit(train[keep], obs[keep].reset_index(drop=True))
            personal = infer(shared, u, local, 1.)
            if fraction:
                result = personal if fraction == 1 else infer(shared, u, local, fraction)
            omitted = infer(omit_model, u)
        result = pd.concat([result, pooled[LEVELS].add_prefix("pooled_"),
                            personal[LEVELS].add_prefix("personal_"),
                            omitted[LEVELS].add_prefix("omit_")], axis=1)
        if frozen:
            previous = infer(frozen.inside, u, v29_local=comparator)
            external = infer(frozen.space, u)
            result = pd.concat([result, previous[LEVELS].add_prefix("v29_"),
                                external[LEVELS].add_prefix("space_")], axis=1)
        if review and paired:
            if (1, "Malignant") in shared:
                conditional = infer(shared, u, local, 1., start="Malignant")
                result["tumor_subtype"] = conditional.cell_subtype
            if (2, "Oligodendrocytes") in shared:
                labels, net, _ = shared[2, "Oligodendrocytes"]
                result["oligo_subtype"] = labels[0] if net is None else labels[net.predict_proba(u).argmax(1)]
        result.index = rows
        records.append(result)
    return pd.concat(records).sort_index()


def training_reference(reference, genes, raw, cells):
    obs, panel, train = load_counts(reference)
    if not obs.house.isin([0, 1]).all() or obs.groupby("patient_id").house.nunique().gt(1).any():
        raise ValueError("Use one source per donor, house=0 or 1")
    obs["house"] = obs.house.astype(bool)
    if any(obs[key].str.strip().eq("").any() for key in ["patient_id", *LEVELS]):
        raise ValueError("Missing reference donor or hierarchy labels")
    if "test" in obs and not obs.test.eq(0).all():
        raise ValueError("Supply training rows only")
    tree = obs[LEVELS].drop_duplicates().set_index("cell_subtype")
    if not tree.index.is_unique or tree.groupby("gbmspace_coarse").cell_type.nunique().gt(1).any():
        raise ValueError("Coarse and subtype labels need unique parents")
    cols = pd.Index(genes.gene_id).get_indexer(panel.gene_id)
    if min(cols) < 0 or not np.array_equal(genes.gene_symbol.values[cols], panel.gene_symbol):
        raise ValueError("Reference panel missing from query or gene symbols disagree")
    use = ~panel.gene_symbol.isin(HOLD).to_numpy()
    if set(cells.patient_id) & set(obs.loc[~obs.house, "patient_id"]):
        raise ValueError("Public donors must have IDs distinct from query donors")
    u = raw[:, cols]
    u.sort_indices()
    y, labels = training_data(train, obs, use, u.sum(1).A1)
    return proc(u[:, use]), tree, y, labels


def annotate(query, reference=None, evidence=None, checks=None, *, frozen=None, force_paired=False):
    if (reference is None) == (frozen is None):
        raise ValueError("Choose exactly one of frozen replay and reference training")
    cells, genes, raw = load_counts(query)
    if "patient_id" not in cells:
        cells["patient_id"] = ""
    if frozen is not None:
        frozen = Frozen(frozen)
        if "qc_version" in cells:
            cells["annotation_version"] = cells.qc_version
        if cells.patient_id.str.strip().eq("").any() or set(cells.patient_id) & frozen.external:
            raise ValueError("Frozen replay needs a patient_id distinct from public donors")
        cols = pd.Index(genes.gene_id).get_indexer(frozen.genes)
        if min(cols) < 0 or genes.gene_symbol.iloc[cols].isin(HOLD).any():
            raise ValueError("Missing frozen feature or inclusion of a held-out marker")
        u = raw[:, cols]
        u.sort_indices()
        x = proc(u)
        del u
        tree = hierarchy(frozen.shared).set_index("cell_subtype")
        if not tree.index.is_unique or tree.groupby("gbmspace_coarse").cell_type.nunique().gt(1).any():
            raise ValueError("Frozen classes need unique parents")
        donors = frozen.donors
        cells["personal_weight"] = cells.patient_id.map(frozen.weights).fillna(0.)
        y = labels = None
    else:
        x, tree, y, labels = training_reference(reference, genes, raw, cells)
        donors = set(labels.loc[labels.house, "patient_id"])
        if "personal_weight" not in cells:
            cells["personal_weight"] = 0.
        if (not cells.personal_weight.between(0, 1).all()
                or cells.groupby("patient_id").personal_weight.nunique().gt(1).any()):
            raise ValueError("Expected a single personal_weight in [0,1] per donor")
    cells["model_genes"] = x.getnnz(1)
    cells["matched"] = cells.patient_id.isin(donors)
    route = cells.get("use_paired_reference", cells.matched)
    if (not route.isin([0, 1]).all() or (route.astype(bool) & ~cells.matched).any()
            or (cells.personal_weight.ne(0) & ~cells.matched).any()):
        raise ValueError("Paired route or nonzero weight without an available personal reference")
    cells["hd40_reference_matched"] = route.astype(bool)
    cells["reference_used_paired"] = cells.matched if force_paired else cells.hd40_reference_matched
    cells.loc[~cells.reference_used_paired, "personal_weight"] = 0.
    revision = evidence is not None and "cnv_status" in evidence
    if revision:
        for marker in MARKERS:
            ix = genes.gene_symbol.eq(marker).to_numpy()
            if not ix.any():
                raise ValueError(f"Revision requires query marker {marker}")
            cells[marker] = raw[:, ix].sum(1).A1
    del raw
    direct = cells.model_genes.ge(5)
    if direct.any():
        pred = predict(cells.loc[direct], x[direct.to_numpy()], y, labels, revision, frozen)
        pred.index = cells.index[direct]
    else:
        prefixes = ["", "pooled_", "personal_", "omit_"] + (["v29_", "space_"] if frozen else [])
        pred = pd.DataFrame(columns=[p + level for p in prefixes for level in LEVELS]
                            + [l + suffix for l in LEVELS for suffix in ("_margin", "_score")] + ["mal_score"])
    result = apply_rules(cells.join(pred), tree, evidence, checks)
    # The pooled fallback is only an internal comparator for the support rules.
    fields = [p + level for p in ("personal_", "omit_") for level in LEVELS]
    result.loc[~result.reference_used_paired, fields] = np.nan
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--query", required=True, type=Path)
    models = parser.add_mutually_exclusive_group(required=True)
    models.add_argument("--frozen", type=Path, help="N6 model directory containing models.tsv")
    models.add_argument("--reference", type=Path, help="Training panel for an independent fit")
    parser.add_argument("--force-paired", action="store_true", help="Use all available personal references")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--evidence", type=Path)
    parser.add_argument("--checks", type=Path)
    args = parser.parse_args()
    if args.checks and not args.evidence:
        parser.error("--checks requires --evidence")
    evidence = pd.read_table(args.evidence, dtype={"cell_uid": str}, keep_default_na=False) if args.evidence else None
    checks = pd.read_table(args.checks) if args.checks else None
    calls = annotate(args.query, args.reference, evidence, checks, frozen=args.frozen, force_paired=args.force_paired)
    calls.to_csv(args.output, sep="\t", index=False, mode="x")


if __name__ == "__main__":
    main()
