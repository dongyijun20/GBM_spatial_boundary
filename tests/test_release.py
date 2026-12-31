import tempfile
import unittest
from pathlib import Path

import pandas as pd

from scripts.release import BASE, EXTRA, compare, export


class ReleaseTest(unittest.TestCase):
    def test_preserve_main_and_paired_subtypes(self):
        main = pd.DataFrame("", index=range(2), columns=BASE + EXTRA)
        main["cell_uid"] = ["0001", "0002"]
        main["patient_id"] = "001"
        main["combined_row_0based"] = [0, 1]
        main["cell_type"] = ["Malignant", "Myeloid"]
        main["cell_subtype"] = ["original", "other"]
        main["matched"] = True
        main["hd40_reference_matched"] = [False, True]
        main["reference_used_paired"] = [False, True]
        paired = main.copy()
        paired["reference_used_paired"] = True
        paired.loc[0, ["cell_type", "cell_subtype", "hd40_cell_subtype"]] = ["Myeloid", "shift", "joint"]
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for name, table in [("main", main), ("paired", paired)]:
                table.to_csv(root / name, sep="\t", index=False)
            export(root / "main", root / "paired", root / "out", "paired_")
            first = pd.read_table(root / "out/02_Annotations.tsv", dtype=str)
            side = pd.read_table(root / "out/02b_paired.tsv", dtype=str)
            self.assertEqual(first.shape, (2, 76))
            self.assertEqual(first.cell_subtype.tolist(), ["original", "other"])
            self.assertEqual(first.paired_cell_subtype.iloc[0], "joint")
            self.assertEqual(side.cell_uid.tolist(), ["0001"])
            self.assertEqual(side.primary_cell_subtype.tolist(), ["original"])
            self.assertEqual(side.cell_subtype.tolist(), ["shift"])
            self.assertEqual(side.paired_joint_subtype.tolist(), ["joint"])
        with self.assertRaises(ValueError):
            compare(main, paired.iloc[::-1], "paired_")
        paired.loc[1, "cell_type"] = "changed"
        with self.assertRaises(ValueError):
            compare(main, paired, "paired_")
