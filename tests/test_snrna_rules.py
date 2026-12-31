"""Synthetic evidence for strict reversals, regional review and keyed alignment."""
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from scripts.snrna_rules import AST, M, OPC, refine


class SingleNucleusRulesTest(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.strict = Path(directory.name) / "strict"
        self.relaxed = Path(directory.name) / "relaxed"
        self.tree = pd.DataFrame({
            "cell_type": [AST, OPC, M, M, M, M],
            "annotation_coarse": [AST, OPC, "AC-like", "OPC-like", "OPC-like", "OPC-other"],
        }, index=["a", "o", "ac", "OPC-1", "OPC-2", "OPC-3"])
        ids = pd.Index([f"{i:03d}" for i in range(1, 13)], name="cell_id")
        base = self.tree.loc[["a", "ac", "OPC-1", "ac", "o", "o", "a", "a", "o", "o", "o", "o"]]
        base = base.assign(cell_subtype=base.index, patient="X", sample="X_T", site="T")
        base.index = ids
        base.loc["004", ["site", "sample"]] = ["P", "X_P"]
        self.base = base.rename(columns={"annotation_coarse": "gbmspace_coarse"})
        candidate = ids.isin(["001", "005", "006", "007", "008", "009", "010", "011", "012"])
        strict = ids.isin(["001", "005"])
        data = base[["sample"]].assign(keep=True, pat_evaluable=True, site_valid=True,
                                       usable=True, cnv_repeat=strict, dual_loo=False,
                                       pat_strict=strict, pat_support=candidate,
                                       halves=strict, arm_votes=np.where(candidate, 3, 0))
        data.loc[["006", "010", "011", "012"], "arm_votes"] = 4
        self.write(data, self.strict / "cnv/evidence.tsv.gz")
        pd.DataFrame({"patient": ["X", "X"], "site": ["T", "P"], "tpr": [.75, .74]}).to_csv(
            self.strict / "cnv/combined_validation.tsv", sep="\t", index=False)
        self.write(pd.DataFrame({"peak_robust": True}, index=["007", "008"]),
                   self.strict / "cnv/transfer/self_stability.tsv.gz")
        self.write(pd.DataFrame({"R3": base.cell_type.eq(OPC), "R4": base.cell_type.eq(AST)}),
                   self.strict / "qc/regions.tsv.gz")
        astro = base.loc[base.cell_subtype.isin(["a", "ac"]), ["sample"]]
        self.write(astro.assign(AC_subtype="ac", Ast_subtype="a", keep=True, hold_both=True,
                                marker_AC=True, expr_A=True, marker_A=True, legacy_A=True,
                                Ast_subtype_agree=True, technical=False),
                   self.strict / "astro/evidence.tsv.gz")
        opc = base.loc[~ids.isin(astro.index), ["sample"]]
        self.write(opc.assign(conditional_M="OPC-3", conditional_O="o", raw_O=3, soupx_O=3,
                              binary_nM=np.where(opc.index == "012", 1, 2), keep=True,
                              expr_M=True, conditional_M_agreement=True, strong_O=True,
                              broad_O=True, technical=False), self.strict / "opc/evidence.tsv.gz")
        for layer in ("raw", "soupx"):
            # The other state has the single highest subtype but less total mass.
            self.write(pd.DataFrame({"OPC-1": .27, "OPC-2": .33, "OPC-3": .4}, index=opc.index),
                       self.strict / f"opc/subtype/{layer}.tsv.gz")
        scores = pd.DataFrame({"atlas_score": .5, "mid_thresh": .5}, index=ids[candidate])
        scores.loc["007", "atlas_score"] = .6
        scores.loc["006", "mid_thresh"] = np.nan
        self.write(scores, self.relaxed / "validation/centers/evidence.tsv.gz")
        for name, lineage in [("Ast", AST), ("OPC", OPC)]:
            d = pd.DataFrame(index=ids[candidate & base.cell_type.eq(lineage)])
            for layer in ("raw", "soupx"):
                d[f"{layer}_core_n"] = d[f"{layer}_shared_n"] = 1
                d[f"{layer}_tumour_n"] = 2
                d[f"{layer}_same_projection"] = .5
            d.loc[d.index.isin(["007", "008"]), "raw_same_projection"] = np.nan
            d.loc[d.index == "010", "soupx_same_projection"] = .49
            d.loc[d.index == "011", "raw_tumour_n"] = 1
            self.write(d, self.relaxed / f"extract/{name}/depth/local.tsv.gz")

    @staticmethod
    def write(data, path):
        path.parent.mkdir(exist_ok=True, parents=True)
        data.iloc[::-1].to_csv(path, sep="\t", index_label="cell_id")

    def test_strict_and_relaxed(self):
        original = self.base.copy()
        out = refine(self.base, self.strict, self.relaxed, self.tree)
        pd.testing.assert_frame_equal(self.base, original)
        self.assertTrue(out.index.equals(self.base.index))
        self.assertEqual(list(out.cell_subtype),
                         ["ac", "a", "o", "ac", "OPC-3", "OPC-2", "ac", "a", "o", "o", "o", "o"])
        self.assertEqual(out.loc["006", "gbmspace_coarse"], "OPC-like")
        self.assertEqual(out.loc["007", "cell_type"], M)

    def test_missing_review_nucleus(self):
        path = self.relaxed / "extract/OPC/depth/local.tsv.gz"
        local = pd.read_table(path, dtype={"cell_id": str}).set_index("cell_id")
        self.write(local.drop(index="006"), path)
        with self.assertRaisesRegex(ValueError, "depth table"):
            refine(self.base, self.strict, self.relaxed, self.tree)
