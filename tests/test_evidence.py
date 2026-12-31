"""Synthetic spatial controls and an annotation -> evidence -> revision replay."""
from pathlib import Path
import tempfile
import unittest

import numpy as np
import pandas as pd
from scipy import sparse

from scripts.annotation import annotate, save_model
from scripts.annotation_rules import MARKERS
from scripts.evidence import FLAGS, PAIRS, build, calibrate, project


class EvidenceTest(unittest.TestCase):
    def test_spatial_calibration(self):
        n = 500
        rng = np.random.default_rng(5)
        tumor = np.arange(n) % 2 == 0
        cells = pd.DataFrame(dict(patient_id="a", stable_broad=True, primary_lt_half_raw=False,
                                  cell_type=np.where(tumor, "Malignant", "Neurons"), cell_subtype="test"))
        tpl = pd.DataFrame(rng.normal(size=(2, 30)), index=["a", "b"], columns=[f"{j}p" for j in range(30)])
        xy = np.column_stack((np.arange(n) % 5, np.zeros(n))) * 500
        z = rng.normal(size=(n, 30)) + tumor[:, None] * tpl.values[0] * 3
        depth, arms = np.full(n, 100), np.full(n, 25)
        status, flags = calibrate(cells, xy, z, depth, arms, tpl)
        self.assertTrue(np.all(status == "ok"))
        self.assertGreater(flags[tumor, 1].mean(), .3)
        self.assertLessEqual(flags[~tumor, 1].mean(), .05)
        status, flags = calibrate(cells, xy * 0, z, depth, arms, tpl)
        self.assertTrue(np.all(status == "no_stratum"))
        self.assertFalse(flags.any())
        status, flags = calibrate(cells, xy, -z, depth, arms, tpl)
        self.assertTrue(np.all(status == "weak_control"))
        self.assertFalse(flags.any())

    def test_replay(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)

            def save(name, table):
                pd.DataFrame(table).to_csv(root / name, index=False, sep="\t")

            # Single-class hierarchy. Keep paired and unpaired strips from the same donor.
            model = {(0, "all"): (["Neurons"], None, [3]), (1, "Neurons"): (["N"], None, [3]),
                     (2, "N"): (["N1"], None, [3])}
            panel = [f"f{i}" for i in range(6)]
            index = []
            for role, donors in [("pooled", "abc"), ("space", "c"), ("v29", "ab"),
                                 ("personal", "abc"), ("omit", "bc"), ("v29_personal", "a")]:
                save_model(root / (role + ".npz"), model, panel, donors)
                index.append(dict(role=role, patient_id="a" if len(index) >= 3 else "",
                                  file=role + ".npz", personal_weight=0.))
            save("models.tsv", index)
            arms = [f"{i}p" for i in range(25)]
            arm_genes = [f"g{i}" for i in range(625)]
            names = arm_genes + panel + MARKERS
            save("genes.tsv", dict(gene_id=names, gene_symbol=names))
            save("genes.tsv.gz", dict(gene_ids=arm_genes, arm=np.repeat(arms, 25)))
            save("standard.tsv", dict(arm=arms, mu=1., loc=0., sd=1.))
            save("template.tsv", {"patient": ["a", "b"], **{k: [i, -i] for i, k in enumerate(arms)}})
            save("validation.tsv", dict(patient=["a", "b"], auc=.85))
            counts = np.ones((4, len(names)), np.int32)
            counts[1, :600] = 0
            counts[3, 625:] = 0
            sparse.save_npz(root / "counts.npz", sparse.csr_matrix(counts))
            ids = ["001", "002", "003", "004"]
            save("cells.tsv", dict(cell_uid=ids, patient_id="a", strip=["X", "X", "Y", "Y"],
                                   total_umi=counts.sum(1), use_paired_reference=[1, 1, 0, 0],
                                   centroid_x_um=81.5, centroid_y_um=81.5))
            mask = np.zeros((70, 70), bool)
            mask[20, 20] = True
            save("masks.tsv", dict(strip=["X", "Y"], path="mask.npz"))
            np.savez(root / "mask.npz", matrix=np.eye(2), offset=np.zeros(2), lo=np.zeros(2), um=1.,
                     primary_mask=mask, secondary_mask=mask, near=[[20, 20]], secondary=np.empty((0, 2)))
            xy = np.array([[81.5, 81.5], [101.5, 81.5], [102., 81.5], [10., 81.5]])
            np.testing.assert_array_equal(project(xy, root / "mask.npz"),
                                          [[1, 0, 1], [0, 0, 1], [0, 0, 0], [0, 1, 1]])
            save("initial.tsv", annotate(root, frozen=root).iloc[::-1])
            save("paired.tsv", {"cell_uid": ids[:2], **{name: [1, 0] for name in PAIRS}})
            evidence = build(root, root / "initial.tsv", root, root)
            self.assertEqual(evidence.cnv_status.tolist(),
                             ["no_stratum", "low_depth", "unpaired", "insufficient_panel"])
            self.assertTrue(evidence.loc[0, "P2_hi"])
            self.assertFalse(evidence.loc[3, FLAGS].any())
            calls = annotate(root, frozen=root, evidence=evidence)
            self.assertTrue(pd.isna(calls.cnv_status.iloc[3]))
            self.assertEqual(calls.cell_type.tolist(), ["Neurons"] * 3 + ["Unclassified"])
            (root / "paired.tsv").unlink()
            np.savez(root / "pairs.npz", genes=panel, patient=["a"]*4, pair=["P2", "Astro", "OPC", "Oligo"],
                     coef=np.zeros((4, 6)), intercept=[0, -1, 1, 1], hi=np.zeros(4), lo=np.zeros(4),
                     ok=[1, 1, 1, 0])
            paired = build(root, root / "initial.tsv", root, root)
            self.assertEqual(paired.loc[0, PAIRS].tolist(), [False, False, True, True, False, False, False])


if __name__ == "__main__":
    unittest.main()
