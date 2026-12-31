"""Replay the v23 and v24 single-nucleus decisions from frozen evidence.

Inputs are keyed by cell_id except the held-out calibration (patient, site).
The review regions are cohort-specific masks. Neither cluster display labels
nor previous adjudication outputs enter the decisions.
"""
import numpy as np
import pandas as pd

M, AST, OPC = "Malignant-like", "Astrocytes", "OPCs"


def _read(path, fields="", flags=""):
    """Read only the declared evidence columns, preserving text identifiers."""
    keys = {k: str for k in ("cell_id", "patient", "sample", "site")}
    keys.update({k: "boolean" for k in flags.split()})
    columns = None if fields is None else ["cell_id", *fields.split(), *flags.split()]
    data = pd.read_table(path, usecols=columns, dtype=keys).set_index("cell_id")
    if not data.index.is_unique or data.index.hasnans or data[flags.split()].isna().any().any():
        raise ValueError(f"Invalid identifier or missing decision flag in {path}")
    return data


def _opc_subtype(directory, ids, hierarchy):
    """Choose the most supported state, then the best subtype in that state."""
    layers = []
    for layer in ("raw", "soupx"):
        p = _read(directory / f"{layer}.tsv.gz", fields=None).loc[ids]
        layers.append(p.filter(regex="^OPC-"))
    scores = (layers[0] + layers[1]) / 2
    if not scores.shape[1] or not np.isfinite(scores.to_numpy()).all().all():
        raise ValueError("Incomplete paired OPC subtype probabilities")
    states = hierarchy.loc[scores.columns, "annotation_coarse"]
    best = scores.T.groupby(states).sum().T.idxmax(axis=1)
    return scores.where(best.to_numpy()[:, None] == states.to_numpy()[None, :]).idxmax(axis=1)


def _matched_support(directory, group, ids, atlas):
    paths = list((directory / "extract").glob(f"{group}*/depth/local.tsv.gz"))
    if len(paths) != 1:
        raise ValueError(f"Expected one {group} depth table")
    columns = [f"{layer}_{key}" for layer in ("raw", "soupx")
               for key in ("core_n", "tumour_n", "shared_n", "same_projection")]
    data = _read(paths[0], " ".join(columns))
    if len(data) != len(ids) or not ids.isin(data.index).all():
        raise ValueError(f"{group} depth table does not match region and patient support")
    data = data.loc[ids]

    def paired(key):
        return data[[f"raw_{key}", f"soupx_{key}"]]

    coexpr = (paired("core_n").ge(1).all(axis=1) & paired("tumour_n").ge(2).all(axis=1)
              & paired("shared_n").ge(1).all(axis=1))
    local = paired("same_projection").ge(.5).all(axis=1)
    # Missing matched controls do not contribute a vote.
    return coexpr & (local | atlas.loc[ids])


def refine(baseline, strict_dir, relaxed_dir, hierarchy):
    """Return the QC-retained baseline with its three annotation levels updated."""
    if not baseline.index.is_unique or baseline.index.hasnans or not hierarchy.index.is_unique:
        raise ValueError("Expected unique nucleus IDs and subtype names")

    def evidence(panel, fields, flags):
        data = _read(strict_dir / panel / "evidence.tsv.gz", "sample " + fields, "keep " + flags)
        data = data.loc[data.keep]
        if not data["sample"].eq(baseline.loc[data.index, "sample"]).all():
            raise ValueError(f"{panel} sample mismatch")
        return data

    cnv = evidence("cnv", "arm_votes", "pat_evaluable site_valid usable cnv_repeat dual_loo "
                   "pat_strict pat_support halves").loc[baseline.index]
    astro = evidence("astro", "AC_subtype Ast_subtype",
                     "hold_both marker_AC expr_A marker_A legacy_A Ast_subtype_agree technical")
    opc = evidence("opc", "conditional_M conditional_O raw_O soupx_O binary_nM",
                   "expr_M conditional_M_agreement strong_O broad_O technical")
    cv = pd.read_table(strict_dir / "cnv/combined_validation.tsv", dtype={"patient": str, "site": str})
    tpr = cv.set_index(["patient", "site"]).tpr
    held = baseline[["patient", "site"]].join(tpr, on=["patient", "site"], validate="m:1").tpr
    positive = cnv.pat_strict & cnv.cnv_repeat & cnv.usable
    clear = (cnv.pat_evaluable & cnv.site_valid & held.ge(.75) & cnv.arm_votes.eq(0)
             & cnv.usable & ~cnv.cnv_repeat & ~cnv.dual_loo)

    result = baseline.copy()

    def assign(mask, proposed, expected):
        chosen = proposed.loc[mask]
        if not chosen.map(hierarchy.cell_type).eq(expected).all():
            raise ValueError(f"Subtype is inconsistent with {expected}")
        result.loc[chosen.index, "cell_subtype"] = chosen

    # v23. Require agreement of expression and RNA copy-number evidence.
    a, o = astro.index, opc.index
    ast = baseline.loc[a, "cell_type"].eq(AST)
    normal_opc = baseline.loc[o, "cell_type"].eq(OPC)
    assign(ast & astro.hold_both & astro.marker_AC & positive.loc[a], astro.AC_subtype, M)
    assign(baseline.loc[a, "cell_type"].eq(M) & astro.expr_A & astro.marker_A & astro.legacy_A
           & astro.Ast_subtype_agree & ~astro.technical & clear.loc[a], astro.Ast_subtype, AST)
    assign(normal_opc & opc.expr_M & opc.conditional_M_agreement & positive.loc[o], opc.conditional_M, M)
    assign(baseline.loc[o, "cell_type"].eq(M) & baseline.loc[o, "gbmspace_coarse"].str.startswith("OPC-")
           & opc.strong_O & opc.broad_O & opc.raw_O.ge(3) & opc.soupx_O.ge(3)
           & ~opc.technical & clear.loc[o], opc.conditional_O, OPC)

    # v24. Only the original normal-lineage review sets can gain calls.
    regions = _read(strict_dir / "qc/regions.tsv.gz", flags="R3 R4").loc[baseline.index]
    peak = _read(strict_dir / "cnv/transfer/self_stability.tsv.gz", flags="peak_robust")
    corroborated = (cnv.halves | cnv.cnv_repeat | cnv.arm_votes.eq(4)
                    | peak.peak_robust.reindex(cnv.index, fill_value=False))
    centers = _read(relaxed_dir / "validation/centers/evidence.tsv.gz", "atlas_score mid_thresh")
    atlas = centers.atlas_score.gt(centers.mid_thresh)
    for group, cohort, rna in (
        ("OPC", regions.R3 & baseline.cell_type.eq(OPC), opc.binary_nM.ge(2)),
        ("Ast", regions.R4 & baseline.cell_type.eq(AST), astro.hold_both & astro.marker_AC),
    ):
        ids = baseline.index[cohort & cnv.pat_support]
        if ids.empty:
            continue
        support = _matched_support(relaxed_dir, group, ids, atlas)
        added = (corroborated.loc[ids] & rna.loc[ids] & support
                 & result.loc[ids, "cell_subtype"].eq(baseline.loc[ids, "cell_subtype"]))
        proposed = (_opc_subtype(strict_dir / "opc/subtype", ids, hierarchy)
                    if group == "OPC" else astro.loc[ids, "AC_subtype"])
        assign(added, proposed, M)

    result["cell_type"] = result.cell_subtype.map(hierarchy.cell_type)
    result["gbmspace_coarse"] = result.cell_subtype.map(hierarchy.annotation_coarse)
    if result[["cell_type", "gbmspace_coarse"]].isna().any().any():
        raise ValueError("Incomplete annotation hierarchy")
    return result
