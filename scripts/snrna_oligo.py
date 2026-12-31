"""Replay v21 mature oligodendrocyte review from private classifier evidence.

The v20 candidate screen, trained full and masked models, original expression
and joint maps, and two neighborhood graphs are inputs. The vascular review
uses a separate RNA tiebreak. No released corrections are read.
"""
from pathlib import Path

import pandas as pd


OLIGO = "Oligodendrocytes"
TYPES = [OLIGO + " 1", OLIGO + " 2"]
LEVELS = ["cell_type", "gbmspace_coarse", "cell_subtype"]


def _cells(path, fields=None):
    frame = pd.read_table(path, dtype={"cell_id": str},
                          usecols=None if fields is None else ["cell_id", *fields])
    if frame.cell_id.isna().any() or not frame.cell_id.is_unique:
        raise ValueError("Missing or duplicate review cell ID")
    return frame.set_index("cell_id")


def _majority(frame, prefix=""):
    scores = frame[[prefix + label for label in TYPES]]
    if not (scores.ge(0) & scores.le(1)).all().all():
        raise ValueError("Missing or invalid oligodendrocyte scores")
    return scores.sum(axis=1).gt(.5)


def _concordant(s, full, masked, evidence):
    if not s.index.equals(full.index) or not s.index.equals(masked.index):
        raise ValueError("Mismatched full and masked review IDs")
    winner = full.best
    selected = (
        s.lineage_recheck & evidence.loc[s.index, "quiet"] & s.usable
        & ~s.paper_fit & ~s.code_fit & ~s.tumor_mk & ~s.technical
        & s.best.eq("Oligo") & s.Oligo.gt(.5) & s.joint.eq(OLIGO) & s.pca.eq(OLIGO)
        & _majority(full) & _majority(masked)
        & winner.isin(TYPES) & winner.eq(masked.best)
        & (winner.eq(s.lrraw_3) | winner.eq(s.lrsoup_3))
        & (winner.eq(s.harmony_TME_subtype) | winner.eq(s.pca_ref_TME_subtype))
    )
    valid = ~s.alert_mixed & s.G3 & s.local_G.gt(.5)
    if not valid[selected].all():
        raise ValueError("Mixed signal or missing mature oligodendrocyte support")
    return winner[selected]


def _check_neighbors(path, cells, reference, tie=False):
    data = pd.read_table(path, dtype={"cell_id": str})
    rows = data[data.cell_id.isin(cells) & data.ref.eq(reference)]
    expected = pd.MultiIndex.from_product([cells, [15, 30, 50]])
    actual = rows.set_index(["cell_id", "k"])
    if not actual.index.is_unique or len(actual) != len(expected) or not expected.isin(actual.index).all():
        raise ValueError("Incomplete oligodendrocyte neighborhood evidence")
    passed = rows.G2.gt(rows.G1) if tie else rows.n_G.gt(rows.k / 2)
    if not passed.all():
        raise ValueError("Oligodendrocyte neighborhood check failed")


def review_oligo(baseline, inputs):
    """Return a copy of a cell_id-indexed baseline with three identity fields revised."""
    inputs = Path(inputs)
    root = inputs / "snrna_adjudication_v21"
    oligo = root / "oligo"
    signals, full, masked, vascular = [
        _cells(oligo / folder / "cells.tsv") for folder in ("signals", "full", "masked", "pericyte")
    ]
    if not baseline.index.is_unique or not signals.index.intersection(vascular.index).empty:
        raise ValueError("Duplicate or overlapping review IDs")
    for source in (signals, vascular):
        original = baseline.loc[source.index, LEVELS]
        if not original.replace({"Malignant-like": "Malignant"}).eq(
                source[LEVELS].replace({"Malignant-like": "Malignant"})).all().all():
            raise ValueError("Review evidence disagrees with the baseline identities")
    fields = "usable technical quiet dual_loo cnv_repeat local_G raw_G soupx_G joint pca tumor_mk".split()
    evidence = _cells(inputs / "snrna_diagnosis_v19/lineage/evidence.tsv.gz", fields)
    changed = _concordant(signals, full, masked, evidence)

    # Only the predefined six-vote tie can enter the RNA tiebreak.
    votes = vascular[["lrraw_best", "lrsoup_best", "harmony_ref_subtype", "pca_ref_subtype",
                      "masked_best", "full_best"]]
    tie = (vascular.v20_best.eq("Oligo") & votes.isin(TYPES).all(axis=1)
           & votes.eq(TYPES[1]).sum(axis=1).eq(3)
           & _majority(vascular, "full_") & _majority(vascular, "masked_"))
    if not tie.all():
        raise ValueError("Expected six concordant lineage calls and a 3:3 subtype tie")
    targets = changed.index.append(vascular.index)
    e = evidence.loc[targets]
    valid = (e.usable & e.quiet & ~e.technical & ~e.dual_loo & ~e.cnv_repeat & ~e.tumor_mk
             & e.local_G.gt(.5) & e.raw_G.ge(3) & e.soupx_G.ge(3) & e.joint.eq(OLIGO) & e.pca.eq(OLIGO))
    if e.isna().any().any() or not valid.all():
        raise ValueError("Failed technical, lineage or RNA copy-number checks")
    for method in ("scVI", "RNA"):
        _check_neighbors(root / method / "neighbors.tsv", targets, "all")
    _check_neighbors(root / "RNA/neighbors.tsv", vascular.index, "oligo", tie=True)

    result = baseline.copy()
    result.loc[targets, LEVELS[:2]] = OLIGO
    result.loc[changed.index, "cell_subtype"] = changed
    result.loc[vascular.index, "cell_subtype"] = TYPES[1]
    return result
