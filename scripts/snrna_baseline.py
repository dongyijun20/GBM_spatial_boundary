"""Rebuild the v18 per-nucleus labels before later review and strict QC.

--inputs is a private checkpoint root. Tables are tab-delimited, keyed by
cell_id. The original names in run() define the layout. Both modes require
the atlas hierarchy, v15 priors, v17 restored-neighbor calls, v18 marker
counts, RNA-CNV evidence, joint mappings, clusters and module calibration.
By default read the raw and SoupX LR votes, per-library malignant LR mass
and module scores. --predict instead scores both singlet H5AD X matrices
using a frozen atlas LR (genes, coef, bias, ix) and frozen target/control
gene sets. It additionally requires anndata. No reviewed v18 labels are read.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import softmax
from sklearn.preprocessing import normalize

M = "Malignant-like"
GROUPS = [M, "Astrocytes", "OPCs", "Oligodendrocytes", "Neurons", "Myeloid",
          "Lymphoid and dendritic", "Vascular-associated"]


def read(path, cols=None, key="cell_id"):
    df = pd.read_table(path, index_col=key, usecols=[key, *cols] if cols else None,
                       keep_default_na=False, na_values=[""], low_memory=False)
    if not df.index.is_unique or df.index.hasnans:
        raise ValueError(f"Invalid {key} in {path.name}")
    return df


def align(table, ids):
    if len(table) != len(ids) or not table.index.is_unique or not ids.is_unique:
        raise ValueError("Mismatched or duplicate IDs")
    return table.loc[ids]


def hierarchy(atlas):
    named = atlas[~atlas.index.str.startswith(("Ambiguous", "Undefined"))].copy()
    named["group"] = named.annotation_coarse.replace({
        "Neurons (Exc)": "Neurons", "Neurons (Inh)": "Neurons", "Lymphocytes": GROUPS[6]})
    named.loc[named.cell_status.eq("Malignant"), "group"] = M
    if not named.group.isin(GROUPS).all() or named.annotation_coarse.isna().any():
        raise ValueError("Unknown lineage")
    return named


def project(counts, genes, model):
    """The atlas LR was fit on ten times the L2-normalized log-CP10K signature."""
    x = counts.astype("float32").tocsr()
    x.eliminate_zeros()
    selected = genes.get_indexer(model["genes"])
    order = np.argsort(model["ix"])
    if (len(genes) != x.shape[1] or (selected < 0).any() or (x.data < 0).any()
            or not np.array_equal(model["ix"][order], np.arange(len(order)))):
        raise ValueError("Invalid counts or atlas model axes")
    x.data = np.log1p(x.data * np.repeat(1e4 / np.maximum(x.sum(1).A1, 1), np.diff(x.indptr)))
    logits = 10 * (normalize(x[:, selected]) @ model["coef"].T) + model["bias"]
    if not np.isfinite(logits).all() or len(order) != logits.shape[1]:
        raise ValueError("Invalid reference predictions")
    return x, logits[:, order]


def module_weights(genes, sets, keys):
    weights = np.zeros((len(genes), len(keys)), dtype="float32")
    for j, key in enumerate(keys):
        for role, sign in (("target", 1), ("control", -1)):
            ix = genes.get_indexer(sets[key][role])
            if not len(ix) or (ix < 0).any():
                raise ValueError(f"Missing genes for {key}")
            weights[ix, j] = sign / len(ix)
    return weights


def conditional(prob, parent, scores, moments, beta):
    """Choose the malignant state by summed mass, then a subtype within that state."""
    if (not np.isfinite(prob).all() or (prob < 0).any() or (prob.sum(1) <= 0).any()
            or not np.isfinite(scores).all() or not (moments["sigma"] > 0).all()):
        raise ValueError("Invalid conditional evidence")
    p = prob / prob.sum(axis=1)[:, None]
    states = np.asarray(parent.unique())
    relation = parent.to_numpy()[:, None] == states[None, :]
    z = np.clip((scores - moments["mu"]) / moments["sigma"], -4, 4)
    sc = np.log(np.maximum(p @ relation.astype("float32"), 1e-15)) + beta * z[:, :len(states)]
    sf = np.log(np.maximum(p, 1e-15)) + beta * z[:, len(states):]
    choice = sc.argmax(axis=1)
    return parent.index[np.where(relation[:, choice].T, sf, -np.inf).argmax(axis=1)]


def library_prediction(root, sample, ids, model, atlas, named, weights, genes):
    import anndata as ad

    paths = [root / name / "samples" / sample for name in ("snrna_qc_v1", "snrna_paired_v15")]
    folder, = [p for p in paths if p.is_dir()]
    votes = []
    for name in ("singlets_raw.h5ad", "ambient/singlets_soupx.h5ad"):
        obj = ad.read_h5ad(folder / name)
        if not obj.var_names.equals(genes) or not obj.obs_names.is_unique:
            raise ValueError("Wrong gene order or duplicate cell IDs")
        x, logits = project(obj[ids].X, genes, model)
        del obj
        frame = pd.DataFrame(logits, index=ids, columns=atlas.index).loc[:, named.index]
        vote = frame.idxmax(axis=1).to_frame("best")
        for k, group in enumerate(GROUPS):
            vote[str(k)] = frame.loc[:, named.group.eq(group)].idxmax(axis=1)
        votes.append(vote)
    # Only the corrected layer feeds the conditional state classifier.
    fine = named.index[named.group.eq(M)]
    return votes, softmax(logits, axis=1)[:, atlas.index.get_indexer(fine)], x @ weights


def classify(root, cells, atlas, named, predict):
    base = root / "snrna_release_v18"
    states = base / "states/branches"
    parent = named.loc[named.group.eq(M), "annotation_coarse"]
    keys = ["coarse_" + k for k in parent.unique()] + ["fine_" + k for k in parent.index]
    validation = states / "validation"
    beta = json.loads((validation / "manifest.json").read_text())["beta"]
    moments = dict(np.load(validation / "moments.npz"))
    calls, raw, soup = [], [], []
    if predict:
        model = dict(np.load(root / "snrna_atlas_v9/reference/full/model.npz"))
        genes = read(root / "snrna_atlas_v9/branches/query_var.tsv", key="gene_ids").index
        panel, = (states / "scores").glob("*/genes.json")
        weights = module_weights(genes, json.loads(panel.read_text())["sets"], keys)
    else:
        for layer, tables in (("raw", raw), ("soupx", soup)):
            tables.append(read(base / "branches/lr" / layer / "votes.tsv.gz"))
    for sample, frame in cells.groupby("sample", sort=False):
        if Path(sample).name != sample or sample in ("", ".."):
            raise ValueError("Invalid sample identifier")
        if predict:
            votes, prob, scores = library_prediction(root, sample, frame.index, model, atlas,
                                                     named, weights, genes)
            raw.append(votes[0])
            soup.append(votes[1])
        else:
            source = states / "samples" / sample
            ids = read(source / "input.tsv.gz").index
            with np.load(source / "LR.npz") as lr:
                if not np.array_equal(lr["labels"], parent.index):
                    raise ValueError("Wrong malignant subtype order")
                prob = align(pd.DataFrame(lr["soupx"], index=ids), frame.index).to_numpy()
            scores = align(read(states / "scores" / sample / "scores.tsv.gz"),
                           frame.index)[keys].to_numpy()
        subtype = conditional(prob, parent, scores, moments, beta)
        calls.append(pd.Series(subtype, index=frame.index))
    return [align(pd.concat(tables), cells.index) for tables in (raw, soup, calls)]


def identity(cells, old, cnv, adjacent, raw, soup, joint, pca, named):
    """Apply the two concordant remapping gates and recover previously excluded nuclei."""
    if cnv.isna().any().any() or not all(pd.api.types.is_bool_dtype(t) for t in cnv.dtypes):
        raise ValueError("Expected complete boolean RNA-CNV and mapping flags")
    ac = (old.eq("Astrocytes") & cnv.repeat_any_path & ~cnv.suspect & (cnv.dual_loo | cnv.all3)
          & (cnv.v13_both_P | cnv.all_AGP) & cnv.H_M & cnv.P_M & ~cnv.all_A)
    opc = (old.eq(M) & cnv.both_OPC_marker & cnv.neither & ~cnv.pair_2 & ~cnv.specific_2
           & cnv.H_OPC & cnv.P_OPC & ~cnv.cnv_repeat & ~cnv.suspect & cnv.usable)
    result = old.mask(ac, M).mask(opc, "OPCs")
    r = cells.loc[cells.excluded]
    marks = np.column_stack([r.n_Driver + r.n_Prolif, r.n_AstRest, r.n_OPCrest, r.n_Oligo,
                             r.n_Neurons, r.n_Mye, r.n_Lym, r[["n_Endo", "n_Mural", "n_VLMC"]].max(axis=1)])
    sources = [raw.best.map(named.group), soup.best.map(named.group), joint.ref_type, pca.ref_type, adjacent]
    votes = [v.loc[r.index].to_numpy()[:, None] == np.array(GROUPS) for v in sources]
    score = sum(w * v for w, v in zip([.5, .5, .5, .5, 1], votes))
    score += .5 * np.minimum(marks / 3, 1)
    score[:, 0] += .5 * (cnv.dual & cnv.code_positive_direction).loc[r.index].to_numpy()
    score += .01 * votes[4] + .005 * votes[1] + .001 * votes[2]
    if not np.isfinite(score).all():
        raise ValueError("Missing marker evidence")
    result.loc[r.index] = np.array(GROUPS)[score.argmax(1)]
    return result


def tme(options, votes, subclusters):
    """Old label, two LR layers and two joint maps contribute one vote per source."""
    mask = [v.to_numpy()[:, None] == options[None, :] for v in votes]
    score = sum(w * v for w, v in zip([1, .5, .5, .5, .5], mask))
    context = pd.DataFrame(score, index=subclusters.index).groupby(subclusters).transform("mean")
    score += .05 * context.to_numpy() + .001 * mask[0] + .0001 * mask[2]
    return options[score.argmax(1)]


def run(root, predict=False):
    atlas = read(root / "snrna_opc_v4/reference/hierarchy.tsv", key="annotation_granular")
    named = hierarchy(atlas)
    base = root / "snrna_release_v18"
    branches = base / "branches"
    cells = read(branches / "input/cells.tsv.gz")
    ids = cells.index
    old = read(root / "snrna_paired_v15/release/metadata.tsv", ["cell_type", "cell_subtype"])
    old = align(old, ids[~cells.excluded]).reindex(ids)
    restored, = (root / "snrna_recheck_v17/restore/tables").glob("review_both_*.tsv.gz")
    adjacent = align(read(restored, ["adjacent_v15_cell_type"]), ids[cells.excluded])
    flags = ("repeat_any_path suspect dual_loo all3 v13_both_P all_AGP H_M P_M all_A "
             "both_OPC_marker neither pair_2 specific_2 H_OPC P_OPC cnv_repeat usable dual "
             "code_positive_direction").split()
    cnv = align(read(base / "cnv/audit/evidence.tsv.gz", flags), ids)
    joint, pca = [align(read(base / "joint" / f, ["ref_type", "TME_subtype"]), ids)
                  for f in ("query.tsv.gz", "branches/pca/labels.tsv.gz")]
    graph = align(read(branches / "Patient/map.tsv.gz"), ids)
    seurat = align(read(branches / "seurat_clusters/clusters.tsv", key="nucleus_id"), ids)
    raw, soup, proposed = classify(root, cells, atlas, named, predict)
    broad = identity(cells, old.cell_type, cnv, adjacent.adjacent_v15_cell_type,
                     raw, soup, joint, pca, named)
    fine = proposed.where(broad.eq(M))
    for k, group in enumerate(GROUPS[1:], 1):
        use = ids[broad.eq(group)]
        if not len(use):
            continue
        options = named.index[named.group.eq(group)].to_numpy()
        votes = [v.loc[use].fillna("") for v in (old.cell_subtype, raw[str(k)], soup[str(k)],
                                                  joint.TME_subtype, pca.TME_subtype)]
        if not all(v.isin(options).all() for v in votes[1:3]):
            raise ValueError("Missing within-lineage LR votes")
        fine.loc[use] = tme(options, votes, graph.loc[use, "sub"])
    out = cells[["barcode", "patient", "sample", "site"]].copy()
    out["cell_type"], out["gbmspace_coarse"], out["cell_subtype"] = broad, fine.map(named.annotation_coarse), fine
    out["leiden_cluster"], out["leiden_subcluster"] = graph.cluster, graph["sub"]
    out["seurat_cluster"] = "C" + seurat.res8.astype(str)
    out[["n_umi_raw", "n_genes_raw", "pct_mito_raw", "n_umi_soupx", "n_genes_soupx", "cycle_phase"]] = (
        cells[["umi", "genes", "mito_pct", "n_umi_soupx", "n_genes_soupx", "phase"]])
    out[["UMAP_1", "UMAP_2"]] = graph[["UMAP_1", "UMAP_2"]]
    if out.isna().any().any() or not fine.map(named.group).eq(broad).all():
        raise ValueError("Incomplete or inconsistent output hierarchy")
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--predict", action="store_true", help="Recompute LR and module scores from singlet counts")
    args = parser.parse_args()
    run(args.inputs, args.predict).to_csv(args.output, mode="x", sep="\t", float_format="%.10g")
