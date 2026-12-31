"""Export the N6 main annotation and a paired-route sensitivity table in matrix order."""
import argparse
from itertools import zip_longest
from pathlib import Path

import numpy as np
import pandas as pd


BASE = """cell_uid patient specimen strip capture nucleus_id cell_type gbmspace_coarse
cell_subtype recommended_resolution type_supported strict_fine stable_broad support
action cnv_status nucleus_x_px nucleus_y_px area_um2 probability neighbors_30um
bins total_umi detected_genes mt_umi qc_pass centroid_x_um centroid_y_um mt_fraction
pass_umi pass_genes pass_mt qc_version model_genes source annotation_version
source_row_0based matrix_row_0based combined_row_0based patient_id annotation_coarse
annotation_granular malignant_state reportable_subtype space_cell_type
space_gbmspace_coarse space_cell_subtype space_comparison""".split()
EXTRA = """matched hd40_reference_matched hd40_cell_subtype hd40_recommended_resolution
hd40_reportable_subtype hd40_space_comparison hd40_strict_fine my12_label my12_shift
my12_raw my12_omit_shift my12_omit_raw my12_shift_runner_up my12_raw_runner_up
my12_reportable my12_evidence my12_shift_score my12_shift_margin my12_raw_score
my12_raw_margin my12_IFN my12_Inflammatory my12_Proliferation my12_Angiogenesis""".split()
JOINT = ["cell_type", "gbmspace_coarse", "cell_subtype", "recommended_resolution"]
CONTROL = JOINT[:3] + ["malignant_state", "recommended_resolution", "type_supported",
                       "strict_fine", "my12_shift", "reportable_subtype"]
KEYS = """cell_uid patient_id strip capture nucleus_id total_umi qc_version
combined_row_0based matrix_row_0based source_row_0based matched hd40_reference_matched""".split()


def compare(main, paired, prefix):
    if not main[KEYS].equals(paired[KEYS]) or not main.cell_uid.is_unique:
        raise ValueError("Main and paired rows must correspond to the same N6 cells in matrix order")
    if (not main.reference_used_paired.equals(main.hd40_reference_matched)
            or not paired.reference_used_paired.equals(main.matched)):
        raise ValueError("Expected the original route and a separate forced-pair run")
    take = main.matched & ~main.hd40_reference_matched
    if not main.loc[~take, CONTROL].equals(paired.loc[~take, CONTROL]):
        raise ValueError("Predictions changed outside the paired sensitivity subset")
    side = paired.loc[take].copy()
    my = side.cell_type.eq("Myeloid")
    # The main table shows paired calls before the conditional My12 override.
    for key in JOINT:
        value = side[key]
        if key in ("cell_subtype", "recommended_resolution"):
            value = value.mask(my, side["hd40_" + key])
        main[prefix + key] = value.reindex(main.index)
    side["paired_joint_subtype"] = main.loc[take, prefix + "cell_subtype"]
    for key in CONTROL:
        side["primary_" + key] = main.loc[take, key]
    return main, side


def export(primary, paired, output, prefix):
    if not prefix.isidentifier() or any(prefix + key in BASE + EXTRA for key in JOINT):
        raise ValueError("Use a distinct identifier prefix")
    output.mkdir(parents=True)
    side_fields = BASE + EXTRA + ["reference_used_paired", "paired_joint_subtype"]
    side_fields += ["primary_" + key for key in CONTROL]
    main_fields = BASE + [prefix + key for key in JOINT] + EXTRA
    rows = 0
    # Read as strings except for routing flags. This preserves IDs and float precision.
    def chunks(path):
        fields = BASE + EXTRA + ["reference_used_paired"]
        flags = {"matched", "hd40_reference_matched", "reference_used_paired"}
        return pd.read_table(path, usecols=fields, dtype={f: bool if f in flags else str for f in fields},
                             keep_default_na=False, chunksize=25000)

    with chunks(primary) as left, chunks(paired) as right:
        for m, p in zip_longest(left, right):
            if m is None or p is None or not np.array_equal(
                    m.combined_row_0based.astype(int), np.arange(rows, rows + len(m))):
                raise ValueError("Expected contiguous zero-based matrix rows in both runs")
            m, p = compare(m, p, prefix)
            for frame, fields, name in [(m, main_fields, "02_Annotations.tsv"),
                                        (p, side_fields, "02b_paired.tsv")]:
                frame[fields].to_csv(output / name, sep="\t", index=False,
                                     mode="a" if rows else "x", header=not rows)
            rows += len(m)
    if not rows:
        raise ValueError("Empty primary annotation")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--primary", required=True, type=Path, help="Main post-My12 calls")
    parser.add_argument("--paired", required=True, type=Path, help="All post-My12 calls after forced pairing")
    parser.add_argument("--output", required=True, type=Path, help="New output directory")
    parser.add_argument("--paired-prefix", default="paired_", help="Header prefix for joint diagnostic calls")
    args = parser.parse_args()
    export(args.primary, args.paired, args.output, args.paired_prefix)
