"""Build the in-house part of an HD training reference from private inputs.

Use training nuclei only. The v29 TSV supplies cell_id, patient, n_umi_soupx,
cell_type, gbmspace_coarse and cell_subtype. The v23 H5AD stores full-gene
SoupX counts in CSR X, indexed by cell ID and Ensembl ID. Its obs labels and
the TSV's display groups are ignored. Supply the ordered panel as a TSV with
gene_id/gene_symbol (or the original ensembl/gene), including review markers.
Keep all three output files private. This export omits the public atlas and
does not reproduce the frozen joint classifiers.
"""
import argparse
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
from scipy import sparse

if __package__:
    from .annotation_rules import LEVELS
else:
    from annotation_rules import LEVELS


def positions(axis, requested):
    ids = pd.Index(axis[axis.attrs["_index"]].asstr()[:])
    wanted = pd.Index(requested)
    for keys in (ids, wanted):
        if keys.empty or not keys.is_unique or (keys.str.strip() == "").any():
            raise ValueError(f"Expected unique, nonempty IDs on {axis.name}")
    take = ids.get_indexer(wanted)
    if (take < 0).any():
        raise ValueError(f"Missing requested IDs on {axis.name}")
    return len(ids), take


def read_panel_counts(h5ad, cells, genes, block_size=4096):
    """Check full-gene totals before subsetting. Return rows in metadata order."""
    totals = pd.to_numeric(cells.n_umi_soupx, errors="raise").to_numpy()
    parts = []
    with h5py.File(h5ad, "r") as f:
        n, rows = positions(f["obs"], cells.cell_id)
        m, cols = positions(f["var"], genes.gene_id)
        if "symbol" in f["var"]:
            symbol = f["var/symbol"]
            if isinstance(symbol, h5py.Group):
                codes = symbol["codes"][:][cols]
                if (codes < 0).any():
                    raise ValueError("Missing panel gene symbol")
                names = symbol["categories"].asstr()[:][codes]
            else:
                names = symbol.asstr()[:][cols]
            if not np.array_equal(names, genes.gene_symbol):
                raise ValueError("Panel symbols disagree with the H5AD")
        x = f["X"]
        if x.attrs.get("encoding-type") != "csr_matrix" or tuple(x.attrs["shape"]) != (n, m):
            raise ValueError("Expected full-gene SoupX CSR X matching obs and var")
        ptr = x["indptr"][:]
        if (ptr.shape != (n + 1,) or ptr.dtype.kind not in "iu" or ptr[0] != 0
                or (ptr[1:] < ptr[:-1]).any() or ptr[-1] != len(x["indices"])
                or ptr[-1] != len(x["data"])):
            raise ValueError("Invalid CSR row pointers")
        order = np.argsort(rows)
        selected = rows[order]
        for lo in range(0, n, block_size):
            hi = min(n, lo + block_size)
            first, stop = np.searchsorted(selected, [lo, hi])
            if first == stop:
                continue
            part = order[first:stop]
            span = slice(ptr[lo], ptr[hi])
            values = x["data"][span]
            if (not np.isfinite(values).all() or (values < 0).any()
                    or (values > np.iinfo(np.int32).max).any()
                    or not np.array_equal(values, np.rint(values))):
                raise ValueError("Expected nonnegative integer SoupX counts")
            block = sparse.csr_matrix((values.astype(np.int32), x["indices"][span],
                                       ptr[lo:hi + 1] - ptr[lo]), shape=(hi - lo, m))
            block.check_format(full_check=True)
            matched = block[rows[part] - lo]
            if not np.array_equal(matched.sum(axis=1, dtype=np.int64).A1, totals[part]):
                raise ValueError("Full-gene SoupX totals disagree with metadata")
            parts.append(matched[:, cols])
    counts = sparse.vstack(parts, format="csr")[np.argsort(order)]
    counts.sum_duplicates()
    counts.eliminate_zeros()
    counts.sort_indices()
    return counts


def export_reference(metadata, h5ad, panel, output):
    output = Path(output)
    if output.exists():
        raise FileExistsError(output)
    cells = pd.read_table(metadata, dtype=str, keep_default_na=False,
                          usecols=lambda c: c in ["cell_id", "patient", "n_umi_soupx", "test", *LEVELS])
    if "test" in cells and not cells.test.eq("0").all():
        raise ValueError("Supply training nuclei only")
    genes = pd.read_table(panel, dtype=str, keep_default_na=False)
    if "gene_id" not in genes:
        genes = genes.rename(columns={"ensembl": "gene_id", "gene": "gene_symbol"})
    genes = genes[["gene_id", "gene_symbol"]]
    if genes.gene_symbol.str.strip().eq("").any() or any(
            cells[k].str.strip().eq("").any() for k in ["patient", *LEVELS]):
        raise ValueError("Missing donor, label or gene symbol")
    tree = cells[LEVELS].drop_duplicates()
    if tree.cell_subtype.duplicated().any() or tree.groupby("gbmspace_coarse").cell_type.nunique().gt(1).any():
        raise ValueError("Each label must have a unique parent")
    counts = read_panel_counts(h5ad, cells, genes)
    obs = cells.rename(columns={"cell_id": "cell_uid", "patient": "patient_id"}).assign(house=1)
    output.mkdir(mode=0o700, parents=True)
    obs[["cell_uid", "patient_id", "house", *LEVELS]].to_csv(output / "cells.tsv", sep="\t", index=False)
    genes.to_csv(output / "genes.tsv", sep="\t", index=False)
    sparse.save_npz(output / "counts.npz", counts)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metadata", type=Path, required=True, help="Per-nucleus training TSV")
    parser.add_argument("--h5ad", type=Path, required=True, help="Full-gene SoupX counts")
    parser.add_argument("--panel", type=Path, required=True, help="Ordered gene ID and symbol TSV")
    parser.add_argument("--output", type=Path, required=True, help="New private reference directory")
    export_reference(**vars(parser.parse_args()))
