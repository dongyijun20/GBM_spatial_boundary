"""Synthetic tests of donor isolation, platform correction and My12c reporting."""
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
from scipy import sparse

from scripts import myeloid as my


class TestMyeloid(unittest.TestCase):
    def test_shift_and_holdout(self):
        means = pd.DataFrame(dict(patient_id=["a", "b", "c", "a", "b"],
                                  platform=["HD"] * 3 + ["snRNA"] * 2,
                                  n=[100, 50, 49, 60, 50], g=[8, 3, 90, 1, 1]))
        np.testing.assert_allclose(my.offset(means, ["g"], None), [4.5])
        diff = my.offset(means, ["g"], "a")
        np.testing.assert_allclose(diff, [2])
        clf = SimpleNamespace(classes_=np.array(["alpha", "beta", "gamma"]),
                              coef_=np.array([[1], [0], [0]]),
                              decision_function=lambda x: np.array([[1., 0., -3.]]))
        call = my.predict(clf, None, diff).iloc[0]
        self.assertEqual((call.my12_raw, call.my12_shift), ("alpha", "beta"))
        scores = 1 / (1 + np.exp([1., 0., 3.]))
        self.assertAlmostEqual(call.my12_shift_margin, (scores[1] - scores[0]) / scores.sum())

    def test_both_sources_required(self):
        ref = pd.DataFrame(dict(house=np.repeat([0, 1], 51), patient_id=np.arange(102) // 17,
                                cell_subtype="alpha"))
        self.assertEqual(my.validated(ref, ref.cell_subtype.to_numpy()), {"alpha"})
        miss = ref.cell_subtype.to_numpy().copy()
        miss[:40] = "Insufficient"
        self.assertFalse(my.validated(ref, miss))
        self.assertFalse(my.validated(ref.iloc[:51], miss[51:]))

    def test_reporting(self):
        base = pd.DataFrame(dict(cell_type=["Myeloid"] * 4 + ["Other"], cell_subtype="old",
                                 stable_broad=True, type_supported=[True, True, True, False, True],
                                 model_genes=25, strict_fine=True, recommended_resolution="subtype",
                                 reportable_subtype="old"))
        labels = ["alpha", my.AMBIGUOUS, "beta", "alpha"]
        pred = pd.DataFrame(dict(my12_shift=labels, my12_raw=labels, my12_shift_margin=.1,
                                 my12_omit_shift=["alpha", my.AMBIGUOUS, "alpha", "alpha"]))
        result = my.revise(base, pred, {"alpha", "beta"})
        self.assertTrue(result.cell_type.equals(base.cell_type))
        self.assertEqual(result.cell_subtype.tolist(), labels + ["old"])
        self.assertEqual(result.recommended_resolution.tolist(),
                         ["subtype", "broad", "broad", "review", "subtype"])
        self.assertEqual(result.reportable_subtype.dropna().tolist(), ["alpha", "old"])
        self.assertEqual(result.my12_evidence.iloc[1], "reference_ambiguous")

    def test_pipeline(self):
        genes = [f"gene{i}" for i in range(25)]
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            query, reference = root / "query", root / "ref"
            for folder in (query, reference):
                folder.mkdir()
                pd.DataFrame(dict(gene_id=genes, gene_symbol=genes)).to_csv(
                    folder / "genes.tsv", sep="\t", index=False)
            cells = pd.DataFrame(dict(cell_uid=[f"cell{i}" for i in range(100)],
                                      patient_id=["NA", "001"] * 50))
            cells.to_csv(query / "cells.tsv", sep="\t", index=False)
            calls = cells.assign(cell_type="Myeloid", model_genes=25, cell_subtype="old",
                                 stable_broad=False, type_supported=False, strict_fine=False,
                                 recommended_resolution="review", reportable_subtype="")
            calls.iloc[::-1].to_csv(root / "calls.tsv", sep="\t", index=False)
            labels = [f"label{i}" for i in range(11)] + [my.AMBIGUOUS]
            ref = pd.DataFrame(dict(cell_uid=[f"nucleus{i}" for i in range(240)],
                                    patient_id=np.repeat(["NA", "001", "c", "d"], 60), house=[1] * 120 + [0] * 120,
                                    cell_type="Myeloid", cell_subtype=labels * 20))
            ref.to_csv(reference / "cells.tsv", sep="\t", index=False)
            rng = np.random.default_rng(123)
            for folder, n in [(query, len(cells)), (reference, len(ref))]:
                sparse.save_npz(folder / "counts.npz", sparse.csr_matrix(rng.integers(1, 9, (n, 25))))
            out = my.run(query, root / "calls.tsv", reference)
            self.assertListEqual(out.patient_id.tolist(), cells.patient_id.tolist())
            calls.iloc[1:].to_csv(root / "incomplete.tsv", sep="\t", index=False)
            with self.assertRaisesRegex(ValueError, "one complete annotation"):
                my.run(query, root / "incomplete.tsv", reference)
            self.assertListEqual(out.cell_uid.tolist(), cells.cell_uid.tolist())
            self.assertTrue(out.my12_omit_shift.isin(labels).all())
            self.assertTrue(out.cell_subtype.equals(out.my12_shift))
            self.assertTrue(out.reportable_subtype.isna().all())
