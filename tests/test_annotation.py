"""Synthetic cells exercise hierarchy, gene alignment, support and vetoes."""
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse

from scripts.annotation import annotate, load_counts, weights
from scripts.annotation_rules import FLAGS, LEVELS, MARKERS, revise


def write_inputs(path, cells, genes, counts):
    path.mkdir()
    cells.to_csv(path / "cells.tsv", sep="\t", index=False)
    genes.to_csv(path / "genes.tsv", sep="\t", index=False)
    sparse.save_npz(path / "counts.npz", sparse.csr_matrix(counts))


class AnnotationTest(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.query = Path(directory.name) / "query"
        self.ref = Path(directory.name) / "reference"
        names = [f"gene{i}" for i in range(56)] + MARKERS
        genes = pd.DataFrame({"gene_id": names, "gene_symbol": names})
        a = np.zeros((2, len(names)), dtype=np.int32)
        a[0, :28] = 5
        a[1, 28:56] = 5
        cells = pd.DataFrame({"cell_uid": [f"ref{i}" for i in range(24)],
                              "patient_id": np.repeat(["X", "Y", "Z"], 8),
                              "house": [1] * 16 + [0] * 8,
                              "cell_type": ["Astrocytes", "Malignant"] * 12,
                              "gbmspace_coarse": ["Astro", "Tumor"] * 12,
                              "cell_subtype": ["A", "M"] * 12})
        write_inputs(self.ref, cells, genes, np.tile(a, (12, 1)))
        q = np.vstack([a, a, a[0]])
        q[3, 28:52] = 0
        q[3, -7:] = 100
        q[4, -4:-2] = 1
        query = pd.DataFrame({"cell_uid": ["001", "002", "003", "004", "005"],
                              "patient_id": "X", "personal_weight": .25})
        write_inputs(self.query, query, genes.iloc[::-1], q[:, ::-1])
        self.evidence = query[["cell_uid"]].copy()
        self.evidence["primary_lt_half_raw"] = False
        for p in ("v29_", "space_"):
            self.evidence[p + "cell_type"] = ["Astrocytes", "Malignant", "Malignant", "", "Malignant"]
            self.evidence[p + "cell_subtype"] = ["A", "M", "M", "", "M"]
        self.checks = pd.DataFrame({"level": LEVELS * 2,
                                    "label": ["Astrocytes", "Astro", "A", "Malignant", "Tumor", "M"],
                                    "n_in": 50, "donors_in": 3, "f1_in": .5,
                                    "n_space": 50, "donors_space": 3, "f1_space": .5})

    def test_prediction(self):
        d = annotate(self.query, self.ref)
        self.assertEqual(d.cell_uid.tolist(), ["001", "002", "003", "004", "005"])
        self.assertEqual(d.cell_subtype.tolist(), ["A", "M", "A", "Unclassified", "A"])
        self.assertEqual(d.model_genes.tolist(), [28, 28, 28, 4, 28])
        self.assertTrue(d.recommended_resolution.eq("review").all())
        self.assertFalse(d.type_supported.any())
        self.assertGreater(d.mal_score.iloc[1], d.mal_score.iloc[0])
        self.assertTrue(np.isnan(d.mal_score.iloc[3]))

    def test_evidence_by_uid(self):
        d = annotate(self.query, self.ref, self.evidence.iloc[::-1], self.checks)
        self.assertEqual(d.recommended_resolution.tolist(), ["subtype", "subtype", "review", "review", "review"])
        self.checks.loc[self.checks.label.eq("A"), "f1_space"] = .49
        d = annotate(self.query, self.ref, self.evidence, self.checks)
        self.assertEqual(d.recommended_resolution.iloc[0], "broad")
        with self.assertRaises(ValueError):
            annotate(self.query, self.ref, self.evidence.iloc[1:])

    def test_veto(self):
        self.evidence[FLAGS] = False
        self.evidence["cnv_status"] = "ok"
        self.evidence.loc[[2, 4], ["cnv_strong", "cnv_possible", "Astro_hi"]] = True
        d = annotate(self.query, self.ref, self.evidence, self.checks)
        self.assertEqual(d.action.tolist(), ["retain", "retain", "to_M", "unclassified", "retain"])
        self.assertEqual(d.cell_subtype.iloc[2], "M")
        self.assertTrue(d.disputed.iloc[4])
        self.assertFalse(d.type_supported.iloc[2])
        self.evidence.loc[2, ["he_inside", "he_guard"]] = True
        d = annotate(self.query, self.ref, self.evidence)
        self.assertEqual(d.cell_subtype.iloc[2], "A")

    def test_opc_revision_requires_paired_oligo_support(self):
        tree = pd.DataFrame({"cell_type": ["Oligodendrocytes"], "gbmspace_coarse": ["OL"]},
                            index=["oligo"])
        d = pd.DataFrame(dict(cnv_status="ok", source="expression", matched=True,
                              model_genes=25, primary_lt_half_raw=False, support=False,
                              cell_type="OPCs", gbmspace_coarse="OPC", cell_subtype="progenitor",
                              oligo_subtype="oligo", action="retain", recommended_resolution="review",
                              Oligo_hi=[False, True]))
        d[MARKERS] = 0
        d[[key for key in FLAGS if key != "Oligo_hi"]] = False
        d["cnv_counter"] = True
        for prefix in ("v29_", "space_", "pooled_", "omit_"):
            d[prefix + "cell_type"] = "Oligodendrocytes"
            d[prefix + "cell_subtype"] = "oligo"
        self.assertListEqual(revise(d, tree).action.tolist(), ["retain", "OPC_to_OL"])

    def test_weights(self):
        cells, _, _ = load_counts(self.ref)
        w = weights(cells, "cell_type", None)
        for kind, expected in [("Malignant", .25), ("Astrocytes", .5)]:
            group = cells.cell_type.eq(kind)
            self.assertAlmostEqual(float(w[group & cells.house.eq(0)].sum() / w[group].sum()), expected)

    def test_unmatched_and_low_depth(self):
        cells, _, counts = load_counts(self.query)
        cells[["cell_uid"]].to_csv(self.query / "cells.tsv", sep="\t", index=False)
        d = annotate(self.query, self.ref)
        self.assertFalse(d.matched.any())
        self.assertEqual(d.cell_subtype.iloc[:2].tolist(), ["A", "M"])
        sparse.save_npz(self.query / "counts.npz", sparse.csr_matrix(counts.shape, dtype="i4"))
        d = annotate(self.query, self.ref)
        self.assertTrue(d.cell_type.eq("Unclassified").all())
        self.assertFalse(d.support.any())

    def test_reject_bad_counts(self):
        a = sparse.csr_matrix(np.full((5, 63), -1, dtype=np.int32))
        sparse.save_npz(self.query / "counts.npz", a)
        with self.assertRaises(ValueError):
            load_counts(self.query)


if __name__ == "__main__":
    unittest.main()
