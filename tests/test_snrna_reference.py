"""Synthetic full-matrix and training inputs with different row and column order."""
import tempfile
import unittest
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
from scipy import sparse

from scripts.annotation import load_counts, training_reference
from scripts.snrna_reference import export_reference, read_panel_counts


class ReferenceTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        base = Path(tmp.name)
        self.h5ad = base / "counts.h5ad"
        self.panel = base / "panel.tsv"
        self.metadata = base / "training.tsv"
        self.output = base / "reference"
        self.cells = pd.DataFrame({
            "cell_id": ["c", "a"], "patient": ["002", "001"],
            "figure_class": ["Malignant", "Malignant"],
            "cell_type": ["Myeloid", "Malignant"],
            "gbmspace_coarse": ["Myeloid", "State"],
            "cell_subtype": ["Subtype A", "Subtype B"],
            "n_umi_soupx": [57, 21],
        })
        self.cells.to_csv(self.metadata, sep="\t", index=False)
        self.genes = pd.DataFrame({"gene_id": list("54321"), "gene_symbol": list("EDCBA")})
        self.genes.to_csv(self.panel, sep="\t", index=False)
        with h5py.File(self.h5ad, "w") as f:
            for axis, ids in [("obs", list("abc")), ("var", list("123456"))]:
                f.create_group(axis).attrs["_index"] = "ids"
                f[axis]["ids"] = ids
            symbol = f["var"].create_group("symbol")
            symbol["categories"] = list("FEDCBA")
            symbol["codes"] = np.arange(6)[::-1]
            x = f.create_group("X")
            a = sparse.csr_matrix(np.arange(1, 19, dtype="f").reshape(3, 6))
            a[1, :] = 1
            a[2, :] = np.arange(7, 13)
            x.attrs["shape"] = a.shape
            x.attrs["encoding-type"] = "csr_matrix"
            for key in ("indptr", "indices", "data"):
                x[key] = getattr(a, key)

    def export(self):
        export_reference(self.metadata, self.h5ad, self.panel, self.output)

    def test_subset_and_train(self):
        self.export()
        obs, panel, counts = load_counts(self.output)
        self.assertEqual(obs.cell_uid.tolist(), ["c", "a"])
        self.assertEqual(obs.patient_id.tolist(), ["002", "001"])
        self.assertEqual(obs.cell_type.tolist(), ["Myeloid", "Malignant"])
        self.assertEqual(obs.house.tolist(), [1, 1])
        self.assertNotIn("figure_class", obs.columns)
        np.testing.assert_array_equal(counts.toarray(), [[11, 10, 9, 8, 7], [5, 4, 3, 2, 1]])
        _, _, _, labels = training_reference(self.output, panel, counts, obs)
        self.assertEqual(set(labels.cell_subtype), {"Subtype A", "Subtype B"})
        with self.assertRaises(FileExistsError):
            self.export()

    def test_legacy_panel_and_separate_blocks(self):
        self.genes.rename(columns={"gene_id": "ensembl", "gene_symbol": "gene"}).to_csv(
            self.panel, sep="\t", index=False)
        self.export()
        _, panel, counts = load_counts(self.output)
        small = read_panel_counts(self.h5ad, self.cells, panel, block_size=1)
        self.assertEqual((small != counts).nnz, 0)

    def test_invalid_inputs(self):
        for column, value, error in [("cell_id", "missing", "Missing requested"),
                                     ("cell_id", "a", "unique"),
                                     ("n_umi_soupx", 45, "totals"),
                                     ("cell_subtype", "Subtype B", "parent")]:
            bad = self.cells.copy()
            bad.loc[0, column] = value
            bad.to_csv(self.metadata, sep="\t", index=False)
            with self.subTest(column=column), self.assertRaisesRegex(ValueError, error):
                self.export()
        self.cells.to_csv(self.metadata, sep="\t", index=False)
        self.genes.iloc[::-1].assign(gene_symbol="wrong").to_csv(self.panel, sep="\t", index=False)
        with self.assertRaisesRegex(ValueError, "symbols disagree"):
            self.export()
        self.genes.to_csv(self.panel, sep="\t", index=False)
        with h5py.File(self.h5ad, "r+") as f:
            f["X/data"][5] = 2.5
        with self.assertRaisesRegex(ValueError, "integer"):
            self.export()
        self.assertFalse(self.output.exists())
