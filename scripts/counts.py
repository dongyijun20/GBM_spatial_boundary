"""N6: pool native 2 µm bins at the nearest StarDist nuclear region within 6 µm."""
import argparse
from math import isqrt
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import shapely as sh
from scipy import sparse
from scipy.spatial import cKDTree


VERSION = "HD40_N6_v1_StarDistB_P040_N6_QC50"
RADIUS_UM = 6.0


def assign(points, tree):
    """1-based polygon row, 0 uncovered, -1 tied. All geometry is in µm."""
    i, j = tree.query(points, predicate="dwithin", distance=RADIUS_UM)
    d2 = sh.distance(points[i], tree.geometries[j]) ** 2
    keep = d2 < RADIUS_UM ** 2
    i, j, d2 = i[keep], j[keep], d2[keep]
    # As in the native kernel, strict interiors rank before exact boundaries.
    # Two overlapping interiors tie regardless of distance to the two centroids.
    inside = np.flatnonzero((d2 == 0) & sh.within(points[i], tree.geometries[j]))
    if len(inside):
        edges = sh.boundary(tree.geometries[j[inside]])
        depth = sh.distance(points[i[inside]], edges)
        d2[inside[depth > 1e-10]] = -1.0
    best = np.full(len(points), np.inf)
    np.minimum.at(best, i, d2)
    closest = np.abs(d2 - best[i]) < 1e-10
    rows = i[closest]
    result = np.zeros(len(points), dtype=np.int32)
    result[rows] = j[closest] + 1
    result[np.bincount(rows, minlength=len(points)) > 1] = -1
    return result


def indices(block, size):
    row, col = (block.column(k).to_numpy() for k in ("array_row", "array_col"))
    for v in (row, col):
        if v.dtype.kind not in "iu" or np.any((v < 0) | (v >= size)):
            raise ValueError("Invalid HD grid coordinates")
    return row.astype(np.int64) * size + col


def barcodes(ids, size):
    # The raw matrix contains the complete row-major grid, including empty bins.
    digits = np.array([f"{i:05d}" for i in range(size)], dtype="S5")
    left = np.char.add(b"s_002um_", digits[ids // size])
    right = np.char.add(digits[ids % size], b"-1")
    return np.char.add(np.char.add(left, b"_"), right)


def map_bins(positions, mask, raw, polygons, scale, size):
    active = np.zeros(size * size, dtype=bool)
    r, c = mask["row"][:], mask["col"][:]
    if any(v.dtype.kind not in "iu" or np.any((v < 0) | (v >= size)) for v in (r, c)):
        raise ValueError("Tissue mask outside the HD grid")
    active[r.astype(np.int64) * size + c] = mask["data"][:].astype(bool)
    tree = sh.STRtree(polygons)
    seen = np.zeros_like(active)
    owner = np.full(len(active), -2, dtype=np.int32)
    with pq.ParquetFile(positions) as pf:
        if pf.metadata.num_rows != len(active) or len(raw) != len(active):
            raise ValueError("Expected the complete 2 µm barcode grid")
        start = 0
        for block in pf.iter_batches(batch_size=200_000):
            ids = indices(block, size)
            names = block.column("barcode").to_numpy(zero_copy_only=False)
            stop = start + len(ids)
            if not np.array_equal(names.astype("S"), barcodes(ids, size)):
                raise ValueError("Position barcode and array coordinates disagree")
            if not np.array_equal(raw[start:stop], barcodes(np.arange(start, stop), size)):
                raise ValueError("Raw barcodes must be in row-major 2 µm grid order")
            start = stop
            seen[ids] = True
            take = active[ids]
            xy = np.column_stack([block.column(k).to_numpy()[take]
                                  for k in ("pxl_col_in_fullres", "pxl_row_in_fullres")])
            if not np.isfinite(xy).all():
                raise ValueError("Non-finite full-resolution coordinates")
            owner[ids[take]] = assign(sh.points(xy * scale), tree)
    if not seen.all():
        raise ValueError("Duplicate or missing position barcode")
    if not np.any(owner > 0):
        raise ValueError("No N6 assignments. Check image registration and pixel size.")
    return owner


def pool(matrix, owner, n, size, mt):
    """Keep zero-count bins in the spatial centroid and count each accepted UMI once."""
    bins = np.flatnonzero(owner > 0)
    rows = owner[bins] - 1
    left = sparse.csr_matrix((np.ones(len(rows), dtype=np.int64), (rows, bins)),
                             shape=(n, len(owner)))
    counts = left @ matrix
    counts.sort_indices()
    total = counts.sum(axis=1).A1
    genes = counts.getnnz(axis=1)
    mito = counts[:, mt].sum(axis=1).A1
    num = np.bincount(rows, minlength=n)

    def mean(coord):
        return np.bincount(rows, weights=2 * coord + 1, minlength=n) / np.where(num, num, np.nan)

    stats = pd.DataFrame(dict(bins=num, total_umi=total, detected_genes=genes, mt_umi=mito,
                              centroid_x_um=mean(bins % size), centroid_y_um=mean(bins // size)))
    if not np.array_equal(total, np.asarray(left @ matrix.sum(axis=1)).ravel()):
        raise RuntimeError("UMI closure failed")
    passed = (total >= 50) & (genes >= 30) & (5 * mito <= total)
    return counts, stats, passed


def label_frames(centers, frames):
    # Nuclei outside a frame still compete for RNA. Apply the frame only after assignment.
    x, y = centers.T
    rows = np.full(len(centers), -1)
    for i, f in enumerate(frames.itertuples()):
        if not (f.left < f.right and f.top < f.bottom):
            raise ValueError("Invalid half-open frame")
        take = (x >= f.left) & (x < f.right) & (y >= f.top) & (y < f.bottom)
        if np.any(rows[take] >= 0):
            raise ValueError("Nucleus belongs to more than one frame")
        rows[take] = i
    return rows


def capture(spec, root):
    scale = float(spec.um_per_pixel)
    if not (np.isfinite(scale) and scale > 0):
        raise ValueError("um_per_pixel must be finite and positive")
    with np.load(root / spec.nuclei, allow_pickle=False) as z:
        ids, xy, prob = z["nucleus_id"], z["xy"], z["prob"]
    n = len(ids)
    if (not n or ids.shape != (n,) or ids.dtype.kind not in "iu" or np.any(ids <= 0)
            or np.any(ids[1:] <= ids[:-1]) or prob.shape != (n,) or xy.shape != (n, 32, 2)
            or not np.isfinite(xy).all() or not np.all((prob > np.float32(.40)) & (prob <= 1))):
        raise ValueError("Expected selected P040 polygons with unique positive nucleus IDs")
    polys = sh.polygons(xy)
    if not sh.is_valid(polys).all():
        raise ValueError("Invalid nucleus polygon")
    centers = sh.get_coordinates(sh.centroid(polys))
    frames = pd.read_csv(root / spec.frames, sep="\t",
                         dtype={"patient_id": str, "strip": str}, keep_default_na=False)
    if (frames.empty or not frames.strip.is_unique or
            any(frames[key].str.strip().eq("").any() for key in ("patient_id", "strip"))):
        raise ValueError("Each strip must have a unique frame and a patient ID")
    bounds = ["left", "top", "right", "bottom"]
    frames[bounds] = frames[bounds].apply(pd.to_numeric)
    if not np.isfinite(frames[bounds].to_numpy()).all():
        raise ValueError("Non-finite frame coordinates")
    frame = label_frames(centers, frames)
    with h5py.File(root / spec.matrix) as h, h5py.File(root / spec.feature_slice) as fs:
        raw = h["matrix"]
        ng, nb = map(int, raw["shape"][:])
        size = isqrt(nb)
        genes = pd.DataFrame({"gene_id": raw["features/id"].asstr()[:],
                              "gene_symbol": raw["features/name"].asstr()[:]})
        if (size**2 != nb or size == 0 or len(genes) != ng or not genes.gene_id.is_unique
                or not np.array_equal(genes.gene_id, fs["features/id"].asstr()[:])):
            raise ValueError("Inconsistent grid or feature order")
        owner = map_bins(root / spec.positions, fs["masks/filtered"], raw["barcodes"],
                         sh.polygons(xy * scale), scale, size)
        # The on-disk 10x genes-by-bins CSC is a bins-by-genes CSR without transposition.
        data = raw["data"][:]
        if data.dtype.kind not in "iu" or np.any(data <= 0):
            raise ValueError("Expected positive integer UMI in the sparse raw matrix")
        mat = sparse.csr_matrix((data.astype(np.int64, copy=False), raw["indices"][:],
                                 raw["indptr"][:]), shape=(nb, ng))
        mat.check_format(full_check=True)
    mt = genes.gene_symbol.str.upper().str.startswith("MT-").to_numpy()
    if not mt.any():
        raise ValueError("Expected mitochondrial genes with MT- symbols")
    counts, cells, passed = pool(mat, owner, n, size, mt)
    keep = passed & (frame >= 0)
    cells["cell_uid"] = [f"SD40:B:capture{spec.capture}:{i}" for i in ids]
    cells["capture"] = spec.capture
    cells["nucleus_id"] = ids
    cells["nucleus_x_px"], cells["nucleus_y_px"] = centers.T
    cells["probability"] = prob
    print(f"{spec.capture}: {n} nuclei, {(frame >= 0).sum()} in frame, {keep.sum()} after QC")
    cells["area_um2"] = sh.area(polys) * scale**2
    cells["neighbors_30um"] = cKDTree(centers).query_ball_point(centers, 30 / scale,
                                                               return_length=True) - 1
    fields = ["strip", "patient_id"]
    if "use_paired_reference" in frames:
        if not frames.use_paired_reference.isin([0, 1]).all():
            raise ValueError("use_paired_reference must be 0 or 1")
        fields.append("use_paired_reference")
    if "specimen" in frames:
        fields.append("specimen")
    if "personal_weight" in frames:
        fields.append("personal_weight")
    cells = cells.loc[keep].reset_index(drop=True)
    cells[fields] = frames.iloc[frame[keep]][fields].reset_index(drop=True)
    cells["patient"] = cells.patient_id
    cells["mt_fraction"] = cells.mt_umi / cells.total_umi
    cells["qc_version"] = VERSION
    cells[["pass_umi", "pass_genes", "pass_mt", "qc_pass"]] = True
    # Original candidate IDs persist. The matrix groups strips within each capture.
    cells["source_row_0based"] = np.arange(len(cells))
    cells = cells.sort_values("strip", kind="stable").reset_index(drop=True)
    cells["matrix_row_0based"] = cells.groupby("strip").cumcount()
    return counts[np.flatnonzero(keep)[cells.source_row_0based.to_numpy()]], cells, genes


def build(captures, output):
    if output.exists():
        raise FileExistsError(output)
    specs = pd.read_csv(captures, sep="\t", dtype=str, keep_default_na=False)
    keys = "capture um_per_pixel nuclei matrix feature_slice positions frames".split()
    if specs.empty or any(specs[key].str.strip().eq("").any() for key in keys) or not specs.capture.is_unique:
        raise ValueError("Missing inputs or duplicate capture ID")
    matrices, tables = [], []
    for spec in specs.itertuples():
        counts, cells, genes = capture(spec, captures.parent)
        if tables and (not genes.equals(first) or not cells.columns.equals(tables[0].columns)):
            raise ValueError("Gene order or frame metadata columns differ across captures")
        if not matrices:
            first = genes
        matrices.append(counts)
        tables.append(cells)
    cells = pd.concat(tables, ignore_index=True)
    if cells.empty or not cells.cell_uid.is_unique:
        raise ValueError("No QC-passing cells or duplicate cell_uid")
    cells["combined_row_0based"] = np.arange(len(cells))
    counts = sparse.vstack(matrices, format="csr")
    np.testing.assert_array_equal(counts.sum(axis=1).A1, cells.total_umi)
    output.mkdir(parents=True)
    sparse.save_npz(output / "counts.npz", counts)
    cells.to_csv(output / "cells.tsv", sep="\t", index=False)
    first.to_csv(output / "genes.tsv", sep="\t", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--captures", type=Path, required=True, help="TSV with one row per capture")
    parser.add_argument("--output", type=Path, required=True, help="New query directory")
    args = parser.parse_args()
    build(args.captures, args.output)
