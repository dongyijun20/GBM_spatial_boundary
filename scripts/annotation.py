"""Train the HD40 hierarchical classifier on a prepared training panel and call cells.

Both directories contain cells.tsv (cell_uid), genes.tsv (gene_id, gene_symbol)
and counts.npz (cell x gene CSR, raw UMI). Reference genes define the panel.
Use training rows only. Supply patient_id, house (1 in-house, 0 public),
cell_type, gbmspace_coarse and cell_subtype in the reference. Query patient_id
is optional. Matched personal_weight defaults to zero and must be fixed per
donor using independent validation. Use globally distinct donor identifiers.

Without --evidence, predictions are exploratory and reporting stays at review.
See annotation_rules.py for the per-cell evidence and class check tables.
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
    cells = pd.read_table(folder / "cells.tsv", dtype={"cell_uid": str, "patient_id": str},
                          keep_default_na=False)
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
            labels = np.unique(t[level])
            net = None
            if len(labels) > 1:
                net = SGDClassifier(loss="log_loss", alpha=.00045, learning_rate="optimal",
                                    max_iter=24, tol=None, average=True, random_state=1812 + i)
                net.fit(x[ix], t[level].to_numpy(str), sample_weight=weights(t, level, matched))
            models[i, parent] = labels, net
    return models


def infer(model, x, personal=None, fraction=0., start=None):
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
            labels, net = model[i, key]
            if net is None:
                pred[rows] = labels[0]
                continue
            post = net.predict_proba(x[rows])
            if fraction and (i, key) in personal:
                labs, local = personal[i, key]
                if not np.array_equal(labels, labs):
                    raise ValueError("Mismatched classes at personalized node")
                post = (1 - fraction) * post + fraction * local.predict_proba(x[rows])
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


def predict(cells, x, train, obs, review):
    shared = fit(train, obs)
    donors = set(obs.loc[obs.house, "patient_id"])
    records = []
    for donor, rows in cells.groupby("patient_id").indices.items():
        u = x[rows]
        fraction = cells.personal_weight.iloc[rows].unique()
        if len(fraction) != 1 or not 0 <= fraction[0] <= 1:
            raise ValueError("Expected a single personal_weight in [0,1] per donor")
        fraction = fraction[0]
        matched = donor in donors
        if fraction and not matched:
            raise ValueError("Nonzero personal_weight without an in-house match")
        pooled = infer(shared, u)
        personal = omitted = result = pooled
        local = {}
        if matched:
            local = fit(train, obs, matched=donor)
            personal = infer(shared, u, local, 1.)
            if fraction:
                result = personal if fraction == 1 else infer(shared, u, local, fraction)
            keep = obs.patient_id.ne(donor).to_numpy()
            if not keep.any():
                raise ValueError("A matched donor requires an independent reference donor")
            omitted = infer(fit(train[keep], obs[keep].reset_index(drop=True)), u)
        result = pd.concat([result, pooled[LEVELS].add_prefix("pooled_"),
                            personal[LEVELS].add_prefix("personal_"),
                            omitted[LEVELS].add_prefix("omit_")], axis=1)
        result["matched"] = matched
        if review and matched:
            if (1, "Malignant") in shared:
                conditional = infer(shared, u, local, 1., start="Malignant")
                result["tumor_subtype"] = conditional.cell_subtype
            if (2, "Oligodendrocytes") in shared:
                labels, net = shared[2, "Oligodendrocytes"]
                result["oligo_subtype"] = labels[0] if net is None else labels[net.predict_proba(u).argmax(1)]
        result.index = rows
        records.append(result)
    return pd.concat(records).sort_index() if records else pd.DataFrame()


def annotate(query, reference, evidence=None, checks=None):
    cells, genes, raw = load_counts(query)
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
    u = raw[:, cols]
    u.sort_indices()
    x = proc(u[:, use])
    cells["model_genes"] = x.getnnz(1)
    if "patient_id" not in cells:
        cells["patient_id"] = ""
    if "personal_weight" not in cells:
        cells["personal_weight"] = 0.
    if set(cells.patient_id) & set(obs.loc[~obs.house, "patient_id"]):
        raise ValueError("Public donors must have IDs distinct from query donors")
    revision = evidence is not None and "cnv_status" in evidence
    if revision:
        for marker in MARKERS:
            ix = genes.gene_symbol.eq(marker).to_numpy()
            if not ix.any():
                raise ValueError(f"Revision requires query marker {marker}")
            cells[marker] = raw[:, ix].sum(1).A1
    del raw
    y, labels = training_data(train, obs, use, u.sum(1).A1)
    del train, u
    direct = cells.model_genes.ge(5)
    if direct.any():
        pred = predict(cells.loc[direct], x[direct.to_numpy()], y, labels, revision)
        pred.index = cells.index[direct]
    else:
        pred = pd.DataFrame(columns=[p + level for p in ("", "pooled_", "personal_", "omit_")
                                     for level in LEVELS] + [l + "_margin" for l in LEVELS] + ["mal_score", "matched"])
    d = cells.join(pred)
    d["matched"] = d.matched.eq(True)
    return apply_rules(d, tree, evidence, checks)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--query", required=True, type=Path)
    parser.add_argument("--reference", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--evidence", type=Path)
    parser.add_argument("--checks", type=Path)
    args = parser.parse_args()
    if args.checks and not args.evidence:
        parser.error("--checks requires --evidence")
    evidence = pd.read_table(args.evidence, dtype={"cell_uid": str}, keep_default_na=False) if args.evidence else None
    checks = pd.read_table(args.checks) if args.checks else None
    calls = annotate(args.query, args.reference, evidence, checks)
    calls.to_csv(args.output, sep="\t", index=False, mode="x")


if __name__ == "__main__":
    main()
