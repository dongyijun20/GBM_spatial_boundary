"""Small synthetic inputs exercise the 2 µm grid, mask, QC and annotation handoff."""
import tempfile
import unittest
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import shapely as sh
from scipy import sparse

from scripts.annotation import annotate
from scripts.counts import assign, build, label_frames, pool


class CountsTest(unittest.TestCase):
    def test_nearest_strict_distance(self):
        polygons = [sh.box(0, 0, 2, 2), sh.box(5, 0, 7, 2)]
        pts = sh.points([[-6, 1], [-5.999, 1], [1, 1], [3.1, 1], [3.5, 1], [4, 1], [13, 1]])
        np.testing.assert_array_equal(assign(pts, sh.STRtree(polygons)), [0, 1, 1, 1, -1, 2, 0])
        # Reversing polygon input cannot change which geometry wins.
        np.testing.assert_array_equal(assign(pts, sh.STRtree(polygons[::-1])), [0, 2, 2, 2, -1, 1, 0])

    def test_interior_boundary_and_tolerance(self):
        tree = sh.STRtree([sh.box(0, 0, 3, 3), sh.box(2, 0, 5, 3)])
        pts = sh.points([[2, 1], [2.5, 1], [3, 1], [2, 0], [0, 0]])
        np.testing.assert_array_equal(assign(pts, tree), [1, -1, 2, -1, 1])
        tree = sh.STRtree([sh.box(-2, 0, -1, 1), sh.box(1, 0, 2, 1)])
        np.testing.assert_array_equal(assign(sh.points([[1e-12, .5], [1e-8, .5]]), tree), [-1, 2])

    def test_nuclear_region_not_center(self):
        # The larger nucleus has the more distant centroid but the closer outline.
        tree = sh.STRtree([sh.box(0, 0, 15, 4), sh.box(18, 1, 19, 3)])
        np.testing.assert_array_equal(assign(sh.points([[16, 2], [16.5, 2]]), tree), [1, -1])

    def test_qc_boundaries(self):
        raw = np.ones((5, 30), dtype=int)
        raw[:, 0] = [10, 9, 10, 11, 3]
        raw[:, 1] = [12, 12, 13, 11, 5]
        raw[2, -1] = 0
        x, stats, passed = pool(sparse.csr_matrix(raw), np.array([1, 2, 3, 4, -1]),
                                4, 3, np.arange(30) == 0)
        np.testing.assert_array_equal(stats.total_umi, [50, 49, 50, 50])
        np.testing.assert_array_equal(passed, [True, False, False, False])
        np.testing.assert_array_equal(x.toarray(), raw[:4])

    def test_frames(self):
        frames = pd.DataFrame(dict(left=[0, 10], top=[0, 0], right=[10, 20], bottom=[20, 20]))
        centers = np.array([[0, 0], [10, 1], [11, 20], [-1, 3]])
        np.testing.assert_array_equal(label_frames(centers, frames), [0, 1, -1, -1])
        frames.loc[1, "left"] = 9
        with self.assertRaises(ValueError):
            label_frames(np.array([[9, 0]]), frames)

    def test_capture_to_annotation(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            query = root / "query"
            rows, cols = np.indices((2, 2)).reshape(2, -1)
            barcodes = [f"s_002um_{r:05d}_{c:05d}-1" for r, c in zip(rows, cols)]
            xy = sh.get_coordinates(sh.buffer(sh.Point(1, 1), .2))[:-1]
            np.savez(root / "nuclei.npz", xy=xy[None], nucleus_id=[7], prob=np.array([.8], "f"))
            # Deliberately reverse the parquet order. Only the first two bins are in tissue.
            positions = pd.DataFrame(dict(array_row=rows, array_col=cols, barcode=barcodes,
                                          pxl_col_in_fullres=2*cols+1, pxl_row_in_fullres=2*rows+1))
            positions.iloc[::-1].to_parquet(root / "xy.parquet", index=False)
            ids = np.array([f"g{i}" for i in range(30)], dtype="S")
            with h5py.File(root / "slice.h5", "w") as h:
                h["features/id"] = ids
                h["masks/filtered/row"] = [0, 0]
                h["masks/filtered/col"] = [0, 1]
                h["masks/filtered/data"] = [1, 1]
            with h5py.File(root / "raw.h5", "w") as h:
                m = h.create_group("matrix")
                m["features/id"] = ids
                m["features/name"] = np.array([b"MT-1", *ids[1:]], dtype="S")
                m["barcodes"] = np.array(barcodes, dtype="S")
                x = sparse.csr_matrix(np.ones((4, 30), dtype=np.int32))
                for key in ("shape", "indices", "indptr", "data"):
                    m[key] = x.shape[::-1] if key == "shape" else getattr(x, key)
            pd.DataFrame([dict(strip="s", patient_id="donor", use_paired_reference=0, left=0, top=0, right=4, bottom=4)]
                         ).to_csv(root / "frames.tsv", sep="\t", index=False)
            spec = dict(um_per_pixel=1, nuclei="nuclei.npz", matrix="raw.h5", feature_slice="slice.h5",
                        positions="xy.parquet", frames="frames.tsv")
            manifest = root / "captures.tsv"
            pd.DataFrame([dict(capture=i, **spec) for i in [1, 2]]).to_csv(manifest, sep="\t", index=False)
            build(manifest, query)
            cells = pd.read_table(query / "cells.tsv")
            self.assertEqual(cells.cell_uid.tolist(), ["SD40:B:capture1:7", "SD40:B:capture2:7"])
            self.assertEqual(cells.patient_id.nunique(), 1)
            self.assertTrue(cells.use_paired_reference.eq(0).all())
            self.assertTrue(cells.qc_version.str.contains("_N6_").all())
            np.testing.assert_array_equal(cells.combined_row_0based, [0, 1])
            self.assertTrue((cells.total_umi == 60).all() and (cells.centroid_x_um == 2).all())
            ref = root / "ref"
            ref.mkdir()
            cells.assign(house=0, patient_id="training", cell_type="Myeloid",
                         gbmspace_coarse="Myeloid", cell_subtype="example").to_csv(
                             ref / "cells.tsv", sep="\t", index=False)
            (ref / "genes.tsv").write_bytes((query / "genes.tsv").read_bytes())
            sparse.save_npz(ref / "counts.npz", sparse.load_npz(query / "counts.npz"))
            calls = annotate(query, ref)
            self.assertTrue(calls.cell_type.eq("Myeloid").all())
            self.assertTrue(calls.recommended_resolution.eq("review").all())
            positions.loc[0, "barcode"] = barcodes[1]
            positions.to_parquet(root / "xy.parquet", index=False)
            with self.assertRaisesRegex(ValueError, "barcode"):
                build(manifest, root / "bad")


if __name__ == "__main__":
    unittest.main()
