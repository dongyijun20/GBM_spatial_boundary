"""Reconstruct the three per-nucleus v29 labels from private annotation evidence.

Start with snrna_baseline.py output or reviewed v21 labels. The reviewed
island mask is tied to the original embedding. Never transfer that mask
to a new cohort by coordinates.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

if __package__:
    from .snrna_oligo import review_oligo
    from .snrna_rules import refine
else:
    from snrna_oligo import review_oligo
    from snrna_rules import refine


LABELS = ["cell_type", "gbmspace_coarse", "cell_subtype"]
KEYS = ["patient", "sample", "site"]
QC = ("n_umi_soupx n_genes_soupx mito_pct vendor_call vendor_pANN "
      "scrublet_score scrublet_call retained").split()


def read(path, columns, key="cell_id"):
    frame = pd.read_table(path, usecols=[key, *columns], dtype={key: str}, index_col=key, low_memory=False)
    if frame.index.hasnans or not frame.index.is_unique or any(not str(v).strip() for v in frame.index):
        raise ValueError(f"Expected one row per nonempty {key} in {path.name}")
    return frame


def validate(labels, hierarchy):
    if labels.empty or labels[KEYS + LABELS].isna().any().any():
        raise ValueError("Missing nuclei, identifiers or hierarchy labels")
    sub = labels.cell_subtype
    if not (sub.map(hierarchy.cell_type).eq(labels.cell_type).all()
            and sub.map(hierarchy.annotation_coarse).eq(labels.gbmspace_coarse).all()):
        raise ValueError("Nucleus labels disagree with the subtype hierarchy")


def mad_bound(x, k):
    center = x.median()
    return center + k * 1.4826 * (x - center).abs().median()


def strict_qc(frame, invalid_scrublet=()):
    """v23. Apply a per-library filter before using any cell identity."""
    if not set(invalid_scrublet).issubset(set(frame["sample"])):
        raise ValueError("Unknown library in the Scrublet exception list")
    values = frame[["n_umi_soupx", "n_genes_soupx", "mito_pct"]]
    if (not frame.retained.eq(True).all() or not np.isfinite(values).all().all()
            or values.lt(0).any().any() or frame["sample"].isna().any()):
        raise ValueError("Expected valid per-library metrics on the retained baseline")
    keep = pd.Series(False, index=frame.index)
    for sample, x in frame.groupby("sample", sort=False):
        u, g = np.log1p(x.n_umi_soupx), np.log1p(x.n_genes_soupx)
        min_umi = max(850, np.expm1(mad_bound(u, -2.5)))
        min_genes = max(550, np.expm1(mad_bound(g, -2.5)))
        low = ((x.n_umi_soupx.lt(min_umi) & x.n_genes_soupx.lt(min_genes))
               | x.n_umi_soupx.lt(800) | x.n_genes_soupx.lt(500))
        mito = x.mito_pct.gt(np.clip(np.expm1(mad_bound(np.log1p(x.mito_pct), 3.5)), 1.5, 5))
        bins = g.groupby(np.floor(u / .15))
        delta = g - bins.transform("median")
        poor = (delta.lt(mad_bound(delta, -3.5)) & delta.lt(np.log(.78))
                & bins.transform("size").ge(50))
        doublet = x.vendor_call.str.lower().eq("doublet") | (
            x.scrublet_call.eq(True) & (sample not in invalid_scrublet))
        dual = x.scrublet_score.rank(pct=True).ge(.95) & x.vendor_pANN.rank(pct=True).ge(.95)
        keep.loc[x.index] = ~(low | mito | poor | doublet | dual)
    return keep


def finalize(labels, excluded):
    """v27 removes only a reviewed list of nuclei. v29 changes the broad name."""
    if not excluded.is_unique or not excluded.isin(labels.index).all():
        raise ValueError("Reviewed exclusions must be a unique subset of the QC-passing IDs")
    out = labels.drop(index=excluded).copy()
    if out.empty:
        raise ValueError("No nuclei remain")
    out["cell_type"] = out.cell_type.replace({"Malignant-like": "Malignant"})
    return out


def annotate(inputs, baseline, *, reviewed=False, invalid_scrublet=(), exclude=None):
    v18 = inputs / "snrna_release_v18"
    hierarchy = read(v18 / "release/hierarchy.tsv", ["cell_type", "annotation_coarse"],
                     key="annotation_granular")
    labels = read(baseline, KEYS + LABELS)
    validate(labels, hierarchy)
    if not reviewed:
        labels = review_oligo(labels, inputs)
        validate(labels, hierarchy)
    qc = read(v18 / "branches/input/cells.tsv.gz", KEYS + QC)
    if len(qc) != len(labels) or not qc.loc[labels.index, KEYS].equals(labels[KEYS]):
        raise ValueError("Baseline and QC library assignments disagree")
    keep = strict_qc(qc, invalid_scrublet)
    kept = labels.loc[keep.index[keep]]
    refined = refine(kept, inputs / "snrna_strict_v23", inputs / "snrna_relaxed_v24", hierarchy)
    if not refined.index.equals(kept.index):
        raise ValueError("Evidence and QC nuclei disagree")
    validate(refined, hierarchy)
    if exclude is None:
        mask = read(inputs / "snrna_review_v27/extract/position/mapped.tsv", ["group"])
        excluded = mask.index[mask.group.eq("OPC")]
        if excluded.empty:
            raise ValueError("Missing reviewed island in the v27 map")
    else:
        excluded = read(exclude, []).index
    result = finalize(refined[KEYS + LABELS], excluded)
    result["n_umi_soupx"] = qc.loc[result.index, "n_umi_soupx"]
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, required=True, help="Private evidence root")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--baseline", type=Path, help="v18 labels before oligo review")
    source.add_argument("--reviewed", type=Path, help="Already reviewed v21 labels")
    parser.add_argument("--invalid-scrublet", action="append", default=[], metavar="SAMPLE",
                        help="Ignore a failed library's binary call only. Repeat as needed.")
    parser.add_argument("--exclude", type=Path, help="Reviewed cell_id TSV instead of the v27 map")
    parser.add_argument("--output", type=Path, required=True, help="New per-nucleus TSV")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a new output file")
    labels = annotate(args.inputs, args.baseline or args.reviewed, reviewed=args.reviewed is not None,
                      invalid_scrublet=args.invalid_scrublet, exclude=args.exclude)
    labels.to_csv(args.output, sep="\t", mode="x")


if __name__ == "__main__":
    main()
