"""Build N6 revision evidence from the first, unrevised --frozen annotation.

Supply a directory containing these independent reference inputs:
* genes.tsv.gz (gene_ids, arm), excluding transfer and review genes
* standard.tsv (arm, mu, loc, sd), template.tsv (patient, one column per arm),
  validation.tsv (patient, auc) from held-out nuclei
* masks.tsv (strip, path) pointing to vessel NPZs relative to this directory
* paired.tsv (cell_uid and the seven paired flags), or a pairs.npz bundle
  with patient, pair, intercept, hi, lo, ok arrays per binary model,
  a model-by-gene coef array and the frozen genes vector in feature order.
The flag table must cover every directly classified, paired cell.
Unavailable flags are False placeholders. Gate interpretation on cnv_status.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.ndimage import map_coordinates
from scipy.spatial import cKDTree
from sklearn.metrics import roc_auc_score

if __package__:
    from .annotation import Frozen, HOLD, load_counts, proc
    from .annotation_rules import FLAGS
else:
    from annotation import Frozen, HOLD, load_counts, proc
    from annotation_rules import FLAGS

CNV, HE, PAIRS = FLAGS[:3], FLAGS[3:6], FLAGS[6:]


def project(xy, path):
    """Project capture RNA centroids (µm) onto 4x downsampled vessel masks."""
    with np.load(path, allow_pickle=False) as a:
        matrix, offset, lo, um = a["matrix"], a["offset"], a["lo"], a["um"].item()
        masks = [a[k] for k in ("primary_mask", "secondary_mask")]
        if (matrix.shape != (2, 2) or offset.shape != (2,) or lo.shape != (2,)
                or not np.isfinite(um) or um <= 0 or not np.isfinite(matrix).all()
                or not np.isfinite([offset, lo]).all() or masks[0].shape != masks[1].shape
                or any(m.ndim != 2 or not m.size or not np.isin(m, [0, 1]).all() for m in masks)):
            raise ValueError("Invalid vessel mask geometry")
        xy4 = (xy @ matrix.T + offset - lo + .5) / 4 - .5
        inside, secondary = [map_coordinates(m.astype(bool), xy4.T[::-1], order=0) for m in masks]
        edge = (np.minimum(xy4 + .5, np.array(masks[0].shape[::-1]) - .5 - xy4)
                * 4 * um).min(axis=1) < 40
        guard = inside | secondary | edge
        for k in ("near", "secondary"):
            points = ((a[k] + .5) * 4 - .5 + lo - offset) @ np.linalg.inv(matrix.T)
            guard |= cKDTree(points).query(xy)[0] <= 20
    return np.column_stack((inside, edge, guard))


def center(x):
    return x - x.mean(1, keepdims=True)


def direction(x):
    x = center(x)
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-10)


def indexed(path, key):
    table = pd.read_table(path, dtype={key: str}, keep_default_na=False).set_index(key)
    if not table.index.is_unique or (table.index.str.strip() == "").any():
        raise ValueError(f"Expected one row per nonempty {key} in {path.name}")
    return table


def arm_reference(root, genes, panel):
    standard = indexed(root / "standard.tsv", "arm")
    template = indexed(root / "template.tsv", "patient")
    valid = indexed(root / "validation.tsv", "patient")
    arms = pd.read_table(root / "genes.tsv.gz", dtype=str, keep_default_na=False)
    if (not template.columns.equals(standard.index) or len(template) < 2
            or not valid.auc.reindex(template.index).between(.75, 1, inclusive="right").all()
            or not np.isfinite(template.to_numpy()).all()
            or not np.isfinite(standard[["mu", "loc", "sd"]]).all().all()
            or not (standard[["mu", "sd"]] > 0).all().all()):
        raise ValueError("Expected validated donor templates and aligned arm scales")
    ix = pd.Index(genes.gene_id).get_indexer(arms.gene_ids)
    j = standard.index.get_indexer(arms.arm)
    if (not arms.gene_ids.is_unique or (ix < 0).any() or (j < 0).any()
            or set(arms.gene_ids).intersection(panel) or genes.gene_symbol.iloc[ix].isin(HOLD).any()
            or len(standard) < 25 or np.any(np.bincount(j, minlength=len(standard)) < 25)):
        raise ValueError("Missing, overlapping or undersized held-out arm panel")
    weights = np.zeros((len(genes), len(standard)), dtype=np.float32)
    weights[ix, j] = 1
    weights /= weights.sum(0)
    return standard, template, ix, weights


def arm_vectors(raw, rows, total, standard, ix, weights):
    depth = np.empty(len(rows), dtype=np.int64)
    values = np.empty((len(rows), len(standard)))
    for first in range(0, len(rows), 4000):
        sl = slice(first, first + 4000)
        block = raw[rows[sl]].astype("f")
        depth[sl] = block[:, ix].sum(1).A1
        block.data = np.log1p(block.data * np.repeat(1e4 / total[sl], np.diff(block.indptr)))
        values[sl] = block @ weights
    values /= np.maximum(values.mean(1, keepdims=True), 1e-10)
    z = center(np.log(.2 + values / standard.mu.to_numpy()))
    z = center(np.clip((z - standard["loc"].to_numpy()) / standard.sd.to_numpy(), -6, 6))
    return z, depth, (values > 0).sum(1)


def calibrate(h, xy, z, depth, narms, template):
    """Cross-calibrate each strip within depth strata using five spatial folds."""
    donor = template.index.get_loc(h.patient_id.iloc[0])
    omit = ~template.columns.str[:-1].isin(["7", "10"])
    all_scores = z @ direction(template.to_numpy()).T
    own = all_scores[:, donor]
    gap = own - np.delete(all_scores, donor, axis=1).mean(1)
    reduced = z[:, omit] @ direction(template.to_numpy()[:, omit])[donor]
    q = np.column_stack((own, gap, reduced))

    stable = (h.stable_broad & ~h.primary_lt_half_raw).to_numpy()
    positive = stable & h.cell_type.eq("Malignant").to_numpy()
    negative = stable & ~h.cell_type.isin(["Malignant", "Astrocytes", "OPCs"]).to_numpy()
    negative &= ~h.cell_subtype.eq("Pericytes 2").to_numpy()
    quality = (depth >= 100) & (narms >= 25)
    x, y = (xy // 500).astype(int).T
    block = (x + 2 * y) % 5
    strata = np.floor(2 * np.log2(np.maximum(1, depth))).astype(int)
    scores = np.full_like(q, np.nan)
    flags = np.zeros(q.shape, bool)
    for fold in range(5):
        test = quality & (block == fold)
        for b in np.unique(strata[test]):
            for radius in (0, 1, 2):
                ref = quality & (block != fold) & (np.abs(strata - b) <= radius)
                neg, pos = ref & negative, ref & positive
                if min(neg.sum(), pos.sum()) >= 80:
                    break
            else:
                continue
            take = test & (strata == b)
            base, sd = q[neg].mean(0), q[neg].std(0)
            if np.any(sd <= 0):
                raise ValueError("Degenerate negative-control scores")
            scores[take] = (q[take] - base) / sd
            n = np.quantile((q[neg] - base) / sd, [.50, .75, .90, .975], axis=0)
            p = np.quantile((q[pos] - base) / sd, [.025, .10, .25, .50], axis=0)
            a, g, o = scores[take].T
            flags[take, 0] = (a >= n[2, 0]) & (g >= n[1, 1]) & (o >= n[0, 2])
            flags[take, 1] = (a >= max(n[3, 0], p[3, 0])) & (g >= n[2, 1]) & (o >= n[1, 2])
            flags[take, 2] = (a <= min(p[0, 0], n[0, 0])) & (g <= min(p[1, 1], n[0, 1])) & (o <= n[0, 2])
    scored = np.isfinite(scores[:, 0])
    ref = scored & (positive | negative)
    valid = min((scored & positive).sum(), (scored & negative).sum()) >= 100
    if valid:
        rate = flags[scored & negative, 1].mean()
        valid = (roc_auc_score(positive[ref], scores[ref, 0]) >= .65
                 and roc_auc_score(positive[ref], scores[ref, 1]) >= .55
                 and rate <= .05 and flags[scored & positive, 1].mean() > rate)
    status = np.select([~quality, ~scored], ["low_depth", "no_stratum"],
                       default="ok" if valid else "weak_control")
    return status, flags & valid


def pair_flags(root, h, raw, rows, cols, panel):
    with np.load(root / "pairs.npz", allow_pickle=False) as a:
        keys = pd.MultiIndex.from_arrays([a["patient"], a["pair"]])
        coef, bias, hi, lo, ok = (a[k] for k in ("coef", "intercept", "hi", "lo", "ok"))
        if (not keys.is_unique or not np.array_equal(a["genes"], panel)
                or coef.shape != (len(keys), len(panel)) or not np.isfinite(coef).all()
                or any(v.shape != (len(keys),) or not np.isfinite(v).all() for v in (bias, hi, lo, ok))
                or not np.isin(ok, [0, 1]).all() or (hi < 0).any() or (lo > 0).any()):
            raise ValueError("Invalid paired classifiers or mismatched feature order")
    names = ["P2", "Astro", "OPC", "Oligo"]
    idx = keys.get_indexer([(h.patient_id.iloc[0], name) for name in names])
    if (idx < 0).any():
        raise ValueError("Missing paired classifier")
    x = raw[rows][:, cols]
    x.sort_indices()
    v = proc(x) @ coef[idx].T + bias[idx]
    high, low = (v > hi[idx]) & ok[idx], (v < lo[idx]) & ok[idx]
    return np.column_stack((high[:, :3], low[:, 1:3], high[:, 3], low[:, 3])).astype(bool)


def build(query, initial, frozen, reference):
    cells, genes, raw = load_counts(query)
    fields = ("cell_uid patient_id strip total_umi source cell_type cell_subtype stable_broad "
              "reference_used_paired primary_lt_half_raw action").split()
    first = pd.read_table(initial, usecols=fields, dtype={c: str for c in fields[:3]}, keep_default_na=False)
    cells["strip"] = cells.strip.astype(str)
    if len(first) != len(cells) or not first.cell_uid.is_unique:
        raise ValueError("Expected one initial call per query cell")
    h = first.set_index("cell_uid").loc[cells.cell_uid].reset_index()
    if (not h[fields[:4]].equals(cells[fields[:4]]) or not np.array_equal(h.total_umi, raw.sum(1).A1)
            or not h.action.isin(["retain", "unclassified"]).all()
            or not h.source.isin(["expression", "insufficient_panel"]).all()):
        raise ValueError("Initial calls must be unrevised and match the query")
    for key in ("reference_used_paired", "primary_lt_half_raw", "stable_broad"):
        if not h[key].isin([0, 1]).all():
            raise ValueError(f"Invalid {key}")
        h[key] = h[key].astype(bool)
    result = h[["cell_uid", "reference_used_paired", "primary_lt_half_raw"]].copy()
    result["cnv_status"] = "insufficient_panel"
    result[FLAGS] = False
    direct = h.source.eq("expression")
    if not direct.any():
        return result
    masks = indexed(reference / "masks.tsv", "strip")
    model = Frozen(frozen)
    cols = pd.Index(genes.gene_id).get_indexer(model.genes)
    if (cols < 0).any():
        raise ValueError("Missing frozen feature")
    paired = direct & h.reference_used_paired
    have_flags = (reference / "paired.tsv").exists()
    if paired.any():
        if have_flags == (reference / "pairs.npz").exists():
            raise ValueError("Supply exactly one of paired.tsv or pairs.npz")
        if have_flags:
            table = indexed(reference / "paired.tsv", "cell_uid")
            values = table.reindex(h.loc[paired, "cell_uid"])[PAIRS]
            if not values.isin([0, 1]).all().all():
                raise ValueError("Missing or nonbinary paired evidence")
            result.loc[paired, PAIRS] = values.to_numpy(bool)
            del values, table
        standard, template, ix, weights = arm_reference(reference, genes, model.genes)
    for strip, group in h.loc[direct].groupby("strip"):
        if group.patient_id.nunique() != 1 or group.reference_used_paired.nunique() != 1:
            raise ValueError("Expected one donor and reference route per strip")
        rows = group.index.to_numpy()
        xy = cells.loc[rows, ["centroid_x_um", "centroid_y_um"]].to_numpy()
        if not np.isfinite(xy).all():
            raise ValueError("Non-finite centroid coordinates")
        result.loc[rows, HE] = project(xy, reference / masks.at[strip, "path"])
        if not group.reference_used_paired.iloc[0]:
            result.loc[rows, "cnv_status"] = "unpaired"
            continue
        donor = group.patient_id.iloc[0]
        if donor not in model.donors or donor not in template.index:
            raise ValueError("Missing donor-specific template or classifier")
        v = arm_vectors(raw, rows, group.total_umi.to_numpy(), standard, ix, weights)
        status, flags = calibrate(group, xy, *v, template)
        result.loc[rows, "cnv_status"] = status
        result.loc[rows, CNV] = flags
        if not have_flags:
            result.loc[rows, PAIRS] = pair_flags(reference, group, raw, rows, cols, model.genes)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for name in ("query", "initial", "frozen", "reference", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    build(args.query, args.initial, args.frozen, args.reference).to_csv(args.output, sep="\t", index=False, mode="x")
