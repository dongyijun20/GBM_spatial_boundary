"""Synthetic checks for per-library filtering and the reviewed v29 export."""
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import pandas as pd

from scripts.snrna import annotate, finalize, read, strict_qc


def library(n):
    return pd.DataFrame({
        "patient": "donor", "sample": "library", "site": "T", "retained": True,
        "n_umi_soupx": 2000, "n_genes_soupx": 1000, "mito_pct": 1.,
        "scrublet_score": 0., "vendor_pANN": 0., "scrublet_call": False,
        "vendor_call": "singlet",
    }, index=pd.Index([f"id{i}" for i in range(n)], name="cell_id"))


class TestNuclei(unittest.TestCase):
    def test_scrublet_exception_preserves_joint_tail(self):
        d = library(80)
        d.loc["id0", "scrublet_call"] = True
        d.loc["id1", ["scrublet_score", "vendor_pANN"]] = 1.
        d.loc["id2", "vendor_call"] = "Doublet"
        d.loc["id3", "vendor_call"] = "Doublet-Low_Confidence"
        d.loc["id4", "scrublet_call"] = True
        d.loc["id4":"id40", "sample"] = "other"
        self.assertEqual(strict_qc(d).sum(), 76)
        keep = strict_qc(d, ["library"])
        self.assertEqual(keep.index[~keep].tolist(), ["id1", "id2", "id4"])
        with self.assertRaises(ValueError):
            strict_qc(d, ["unknown"])

    def test_quality_and_bin_size(self):
        d = library(60)
        d.loc["id0", "n_genes_soupx"] = 700
        d.loc["id1", "mito_pct"] = 1.51
        d.loc["id2", "n_umi_soupx"] = 799
        d.loc["id3", "n_genes_soupx"] = 499
        self.assertTrue(strict_qc(d.iloc[:49]).iloc[0])
        self.assertEqual(strict_qc(d).sum(), 56)
        d.loc["id0", "retained"] = False
        with self.assertRaises(ValueError):
            strict_qc(d)

    def test_reviewed_ids_and_display_labels(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            folder = root / "snrna_release_v18"
            (folder / "release").mkdir(parents=True)
            (folder / "branches/input").mkdir(parents=True)
            q = library(8)
            q.to_csv(folder / "branches/input/cells.tsv.gz", sep="\t")
            b = q[["patient", "sample", "site"]].assign(
                figure_class="Malignant", cell_type="OPCs", cell_subtype="sub", gbmspace_coarse="OPCs")
            b.loc["id0", ["cell_type", "gbmspace_coarse", "cell_subtype"]] = ["Malignant-like", "AC", "a"]
            tree = b[["cell_subtype", "cell_type", "gbmspace_coarse"]].drop_duplicates()
            tree.columns = ["annotation_granular", "cell_type", "annotation_coarse"]
            tree.to_csv(folder / "release/hierarchy.tsv", sep="\t", index=False)
            path, mask = root / "start.tsv", root / "mask.tsv"
            b.iloc[::-1].to_csv(path, sep="\t")
            mask.write_text("cell_id\nid2\n")
            with patch("scripts.snrna.refine", side_effect=lambda x, *args: x):
                result = annotate(root, path, reviewed=True, exclude=mask)
            self.assertEqual(result.index.tolist(), q.drop(index="id2").index.tolist())
            self.assertEqual(result.cell_type.tolist(), ["Malignant"] + ["OPCs"] * 6)
            self.assertNotIn("figure_class", result)
            with self.assertRaises(ValueError):
                finalize(b, pd.Index(["unknown"]))
            mask.write_text("cell_id\nid1\nid1\n")
            with self.assertRaises(ValueError):
                read(mask, [])
