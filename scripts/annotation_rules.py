"""HD40 support and revision rules.

--evidence is a TSV keyed by cell_uid, one row per query cell. Frozen
replay recomputes independent v29 and space labels. A new fit needs
v29_cell_type, v29_cell_subtype, space_cell_type, space_cell_subtype and
primary_lt_half_raw (primary count below half of raw) for consensus.
A complete revision panel adds cnv_status, the CNV and paired
classifier flags below, he_inside, he_edge and he_guard. cnv_status must be
'ok' for revision. he_guard includes lumen, edge and both 20 um vessel masks.
Supply binary flags as 0/1 or True/False. Flags are external measurements or
calibrated calls, not inferred from the predicted label.

--checks contains one row per level, label with n_in, donors_in, f1_in,
n_space, donors_space, f1_space from held-out, depth-matched nuclei. Absent
class checks never pass. Do not use class support to estimate proportions.
"""
import numpy as np
import pandas as pd

LEVELS = ["cell_type", "gbmspace_coarse", "cell_subtype"]
MARKERS = "RGS5 VWF PECAM1 AQP4 ALDH1L1 EGFR PDGFRA".split()
FLAGS = ("cnv_possible cnv_strong cnv_counter he_inside he_edge he_guard "
         "P2_hi Astro_hi OPC_hi Astro_lo OPC_lo Oligo_hi Oligo_lo").split()
M, AST, OP, OL = "Malignant", "Astrocytes", "OPCs", "Oligodendrocytes"


def apply_rules(d, tree, evidence=None, checks=None):
    """Preserve provisional calls where independent evidence is unavailable."""
    d = d.copy()
    direct = d.model_genes.ge(5)
    d["source"] = np.where(direct, "expression", "insufficient_panel")
    d.loc[~direct, LEVELS] = "Unclassified"
    stable = d.model_genes.ge(25)
    for level, margin, flag in zip(LEVELS, [.15, .10, .10], ["support", "coarse_support", "fine_support"]):
        stable &= (d[level].eq(d["pooled_" + level]) & d[level].eq(d["personal_" + level])
                   & d[level + "_margin"].ge(margin))
        d[flag] = stable.copy()
    d["stable_broad"] = d["strict_fine"] = False
    d["recommended_resolution"] = "review"
    d["action"] = np.where(direct, "retain", "unclassified")
    d["disputed"] = False
    d["revision_assessed"] = False
    if evidence is not None or "v29_cell_type" in d:
        d = review(d, tree, evidence, checks)
    if "cnv_status" in d:
        d.loc[~direct, "cnv_status"] = pd.NA
    d["type_supported"] = d.recommended_resolution.isin(["broad", "subtype"])
    d["reportable_subtype"] = d.cell_subtype.where(d.recommended_resolution.eq("subtype"))
    d["annotation_coarse"] = d.gbmspace_coarse
    d["annotation_granular"] = d.cell_subtype
    d["malignant_state"] = d.gbmspace_coarse.where(d.cell_type.eq(M))
    return d


def review(d, tree, evidence, checks):
    if evidence is not None:
        if not evidence.cell_uid.is_unique or set(evidence.cell_uid) != set(d.cell_uid):
            raise ValueError("Evidence must cover exactly the query cell_uid set once")
        e = evidence.set_index("cell_uid").loc[d.cell_uid].reset_index(drop=True)
        if "reference_used_paired" in e and not e.reference_used_paired.eq(d.reference_used_paired).all():
            raise ValueError("Evidence belongs to another reference route")
    else:
        e = pd.DataFrame(index=d.index)
    frozen = "v29_cell_type" in d
    if frozen and "primary_lt_half_raw" not in e:
        e["primary_lt_half_raw"] = 2 * d.total_umi < d.raw_umi if "raw_umi" in d else False
    full = "cnv_status" in e
    required = ["primary_lt_half_raw"] + (FLAGS if full else [])
    if set(FLAGS).intersection(e) and not full:
        raise ValueError("Provide all revision flags and cnv_status together")
    for flag in required:
        if flag not in e or not e[flag].isin([0, 1]).all():
            raise ValueError(f"Expected binary evidence column {flag}")
        e[flag] = e[flag].astype(bool)
    fields = [] if frozen else [p + l for p in ("v29_", "space_") for l in ("cell_type", "cell_subtype")]
    d = d.join(e[fields + required + (["cnv_status"] if full else [])])
    d["stable_broad"] = (d.support & d.cell_type.eq(d.omit_cell_type)
                         & d.cell_type.eq(d.v29_cell_type) & d.cell_type.eq(d.space_cell_type))
    d["malignancy_conflict"] = (d.source.eq("expression")
                                 & ((d.cell_type.eq(M) != d.v29_cell_type.eq(M))
                                    | (d.cell_type.eq(M) != d.space_cell_type.eq(M))))
    if evidence is None:
        return d
    broad = d.stable_broad & ~d.primary_lt_half_raw
    fine = pd.Series(False, index=d.index)
    if checks is not None:
        if checks.duplicated(["level", "label"]).any():
            raise ValueError("Class checks require unique (level, label)")
        gates = {}
        for ref in ("in", "space"):
            passed = checks.loc[checks["n_" + ref].ge(50) & checks["donors_" + ref].ge(3)
                                & checks["f1_" + ref].between(.5, 1)]
            gates[ref] = np.logical_and.reduce([
                d[level].isin(passed.loc[passed.level.eq(level), "label"]) for level in LEVELS])
        overlap = d.cell_subtype.eq(d.v29_cell_subtype) | d.cell_subtype.eq(d.space_cell_subtype)
        d["strict_fine"] = (d.fine_support & gates["in"] & overlap
                            & d.cell_subtype.eq(d.omit_cell_subtype))
        fine = broad & d.strict_fine & ((d.cell_type.eq(M) & d.reference_used_paired)
                                        | (d.cell_type.ne(M) & gates["space"]))
    d["recommended_resolution"] = np.select([fine, broad], ["subtype", "broad"], default="review")
    return revise(d, tree) if full else d


def consensus(d, parent):
    """Require two votes for a subtype and no competing two-vote subtype."""
    votes = pd.concat([d[p + "cell_subtype"].where(d[p + "cell_type"].eq(parent))
                       for p in ("v29_", "space_", "pooled_", "omit_")], axis=1)
    votes = votes[votes.notna().sum(axis=1) >= 2]
    a = votes.stack().rename("label").reset_index()
    counts = a.groupby([a.columns[0], "label"]).size().reset_index(name="n")
    good = counts[counts.n.ge(2)]
    return good[~good.duplicated(good.columns[0], keep=False)].set_index(good.columns[0]).label.reindex(d.index)


def revise(d, tree):
    """Apply the paired RNA, chromosome-arm and image veto rules after transfer."""
    d["revision_assessed"] = d.cnv_status.eq("ok") & d.source.eq("expression")
    if (d.revision_assessed & ~d.get("reference_used_paired", d.matched)).any():
        raise ValueError("Paired revision requires a matched donor")
    if ((d.cnv_strong & ~d.cnv_possible) | (d.cnv_possible & d.cnv_counter)
            | ((d.he_inside | d.he_edge) & ~d.he_guard)).any():
        raise ValueError("Inconsistent chromosome-arm or vessel flags")
    q = d.revision_assessed & d.model_genes.ge(25) & ~d.primary_lt_half_raw
    p2, ast, opc = d.cell_subtype.eq("Pericytes 2"), d.cell_type.eq(AST), d.cell_type.eq(OP)
    target = p2 | ast | opc
    votes = sum(d[p + "cell_type"].eq(M).astype(int) for p in ("v29_", "space_", "pooled_", "omit_"))
    dual = d.EGFR.gt(0) & d.PDGFRA.gt(0)
    vasc = d.RGS5.gt(0) | d.VWF.gt(0) | d.PECAM1.gt(0)
    astro = d.AQP4.gt(0) & d.ALDH1L1.gt(0)
    pair = (p2 & d.P2_hi) | (ast & d.Astro_hi) | (opc & d.OPC_hi)
    lineage = (p2 & vasc) | (ast & astro)
    image = d.he_inside | d.he_edge | (p2 & d.he_guard)
    screen = q & target & d.cnv_possible & (pair | (dual & votes.gt(0)))
    strong = d.revision_assessed & d.cnv_strong
    switch = (q & target & strong & votes.gt(0) & (pair | (dual & votes.ge(2) & ~d.support))
              & ~lineage & ~image)
    counter = q & d.cnv_counter & ~d.support & ~dual & ~d.he_inside & ~d.he_edge
    rev_m = counter & d.cell_type.eq(M)
    ra, ro, rl = (consensus(d, kind) for kind in (AST, OP, OL))
    act_a = rev_m & astro & d.Astro_lo & ra.notna()
    act_o = rev_m & d.PDGFRA.gt(0) & d.OPC_lo & d.Oligo_lo & ro.notna()
    missing = pd.Series(index=d.index, dtype=object)
    act_l = counter & opc & d.Oligo_hi & rl.eq(d.get("oligo_subtype", missing)) & rl.notna()
    for level in LEVELS:
        d["initial_" + level] = d[level]
    for mask, kind, sub, action in (
        (switch, M, d.get("tumor_subtype", missing), "to_M"),
        (act_a & ~act_o, AST, ra, "M_to_Astro"),
        (act_o & ~act_a, OP, ro, "M_to_OPC"),
        (act_l, OL, rl, "OPC_to_OL"),
    ):
        if not mask.any():
            continue
        if not sub[mask].map(tree.cell_type).eq(kind).all():
            raise ValueError("Revision subtype missing from reference hierarchy")
        d.loc[mask, "cell_type"] = kind
        d.loc[mask, "gbmspace_coarse"] = sub[mask].map(tree.gbmspace_coarse)
        d.loc[mask, "cell_subtype"] = sub[mask]
        d.loc[mask, "action"] = action
    d["disputed"] = screen | (strong & target) | d.cell_type.ne(d.initial_cell_type)
    d.loc[d.disputed, "recommended_resolution"] = "review"
    d.loc[d.disputed, ["support", "coarse_support", "fine_support", "strict_fine", "stable_broad"]] = False
    return d
