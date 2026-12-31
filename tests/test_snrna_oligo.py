"""Two synthetic v21 review routes and conservative failure conditions."""
import tempfile
import unittest
from pathlib import Path

import pandas as pd

from scripts.snrna_oligo import OLIGO, TYPES, review_oligo


def write(path, frame):
    path.parent.mkdir(exist_ok=True, parents=True)
    frame.to_csv(path, sep="\t")


class OligoTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.inputs = Path(temp.name)
        self.root = self.inputs / "snrna_adjudication_v21"
        self.oligo = self.root / "oligo"
        self.base = pd.DataFrame({
            "patient": "X", "sample": "S", "site": "T",
            "cell_type": ["Malignant", "Malignant", "Vascular-associated"],
            "gbmspace_coarse": ["State", "State", "Vascular-associated"],
            "cell_subtype": ["State 1", "State 1", "Pericytes 2"],
        }, index=pd.Index(["agree", "retain", "vascular"], name="cell_id"))
        evidence = pd.DataFrame(dict(usable=True, quiet=True, technical=False, dual_loo=False,
                                     cnv_repeat=False, local_G=.7, raw_G=3, soupx_G=4,
                                     joint=OLIGO, pca=OLIGO, tumor_mk=False), index=self.base.index)
        write(self.inputs / "snrna_diagnosis_v19/lineage/evidence.tsv.gz", evidence)
        signals = self.base.iloc[:2].join(evidence).assign(
            lineage_recheck=True, alert_mixed=False, G3=True, code_fit=False, paper_fit=False,
            best="Oligo", Oligo=.8, lrraw_3=TYPES[0], lrsoup_3=TYPES[1],
            harmony_TME_subtype=TYPES[0], pca_ref_TME_subtype=TYPES[1])
        write(self.oligo / "signals/cells.tsv", signals)
        scores = pd.DataFrame({TYPES[0]: [.4, .4], TYPES[1]: [.3, .3], "best": TYPES[0]},
                              index=signals.index)
        write(self.oligo / "full/cells.tsv", scores)
        scores.loc["retain", TYPES[1]] = .1
        write(self.oligo / "masked/cells.tsv", scores)
        self.vascular = self.base.iloc[2:].assign(
            lrraw_best=TYPES[0], lrsoup_best=TYPES[0], harmony_ref_subtype=TYPES[1],
            pca_ref_subtype=TYPES[1], full_best=TYPES[0], masked_best=TYPES[1], v20_best="Oligo")
        for prefix in ("full_", "masked_"):
            self.vascular[prefix + TYPES[0]] = .45
            self.vascular[prefix + TYPES[1]] = .35
        write(self.oligo / "pericyte/cells.tsv", self.vascular)
        self.neighbors = pd.DataFrame(
            [(cell, ref, k, k - 1, 1, k - 1)
             for cell in self.base.index for k in (15, 30, 50) for ref in ("all", "oligo")],
            columns=["cell_id", "ref", "k", "n_G", "G1", "G2"]).set_index("cell_id")
        for method in ("scVI", "RNA"):
            write(self.root / method / "neighbors.tsv", self.neighbors)

    def test_both_paths_and_strict_majority(self):
        out = review_oligo(self.base, self.inputs)
        self.assertEqual(out.cell_subtype.tolist(), [TYPES[0], "State 1", TYPES[1]])
        self.assertEqual(out.gbmspace_coarse.tolist(), [OLIGO, "State", OLIGO])
        self.assertEqual(out.cell_type.tolist(), [OLIGO, "Malignant", OLIGO])
        self.assertEqual(self.base.loc["agree", "cell_type"], "Malignant")
        pd.testing.assert_series_equal(out["sample"], self.base["sample"])

    def test_missing_or_discordant_neighbors(self):
        self.neighbors.loc["vascular", "G2"] = 1
        write(self.root / "RNA/neighbors.tsv", self.neighbors)
        with self.assertRaisesRegex(ValueError, "neighborhood check"):
            review_oligo(self.base, self.inputs)
        write(self.root / "scVI/neighbors.tsv", self.neighbors.iloc[2:])
        with self.assertRaisesRegex(ValueError, "Incomplete"):
            review_oligo(self.base, self.inputs)

    def test_tiebreak_requires_tied_votes(self):
        self.vascular["full_best"] = TYPES[1]
        write(self.oligo / "pericyte/cells.tsv", self.vascular)
        with self.assertRaisesRegex(ValueError, "subtype tie"):
            review_oligo(self.base, self.inputs)
