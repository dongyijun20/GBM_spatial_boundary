"""Synthetic checks for reference projection, hierarchy and adjudication."""
import unittest

import numpy as np
import pandas as pd
from scipy import sparse

from scripts.snrna_baseline import (M, align, conditional, hierarchy, identity,
                                    module_weights, project, tme)


class BaselineTest(unittest.TestCase):
    def test_projection_scale_and_order(self):
        counts = sparse.csr_matrix([[5, 0, 5], [0, 3, 0]])
        model = dict(genes=["b", "a"], coef=np.eye(2), bias=np.array([1, 2]), ix=np.array([1, 0]))
        genes = pd.Index(["a", "b", "c"])
        x, logits = project(counts, genes, model)
        np.testing.assert_allclose(logits, [[12, 1], [2, 11]])
        panel = {"module": {"target": ["a", "c"], "control": ["b"]}}
        scores = x @ module_weights(genes, panel, ["module"])
        np.testing.assert_allclose(scores.ravel(), [np.log1p(5000), -np.log1p(10000)])
        with self.assertRaises(ValueError):
            project(counts, pd.Index(["x", "b", "c"]), model)

    def test_parent_before_subtype_and_module_clipping(self):
        parent = pd.Series(["first", "first", "second"], index=["f1", "f2", "s1"])
        prob = np.array([[.25, .30, .45], [.25, .30, .45], [.98, .01, .01]])
        z = np.array([[0, 0, 0, 0, 0], [0, 1, 0, 0, 0], [0, 100, 0, 0, 0]])
        calibration = {"mu": np.zeros(5), "sigma": np.ones(5)}
        calls = conditional(prob, parent, z, calibration, .5)
        self.assertEqual(list(calls), ["f2", "s1", "f1"])
        with self.assertRaises(ValueError):
            conditional(prob * 0, parent, z, calibration, .5)

    def test_recover_and_remap(self):
        named = hierarchy(pd.DataFrame({"annotation_coarse": ["tumor", "OPCs", "Neurons (Exc)"],
                                        "cell_status": ["Malignant", "TME", "TME"]},
                                       index=["t", "o", "e"]))
        ids = pd.Index(["a", "b", "c", "d"])
        counts = "n_Driver n_Prolif n_AstRest n_OPCrest n_Oligo n_Neurons n_Mye n_Lym n_Endo n_Mural n_VLMC"
        cells = pd.DataFrame(0, index=ids, columns=counts.split())
        cells["excluded"] = [False, False, False, True]
        old = pd.Series(["Astrocytes", M, M, None], index=ids)
        flags = ("repeat_any_path suspect dual_loo all3 v13_both_P all_AGP H_M P_M all_A "
                 "both_OPC_marker neither pair_2 specific_2 H_OPC P_OPC cnv_repeat usable dual "
                 "code_positive_direction").split()
        cnv = pd.DataFrame(False, index=ids, columns=flags)
        cnv.loc["a", ["repeat_any_path", "dual_loo", "all_AGP", "H_M", "P_M"]] = True
        cnv.loc[["b", "c"], ["both_OPC_marker", "neither", "H_OPC", "P_OPC", "usable"]] = True
        cnv.loc["c", "cnv_repeat"] = True
        adj = pd.Series(["Neurons"], index=["d"])
        ref = pd.DataFrame({"best": ["e"], "ref_type": ["OPCs"]}, index=["d"])
        result = identity(cells, old, cnv, adj, ref, ref, ref, ref, named)
        self.assertEqual(result.tolist(), [M, "OPCs", M, "Neurons"])

    def test_tie_and_key_alignment(self):
        # Subcluster support outweighs the old-label preference in the first tie.
        votes = [pd.Series(list(row)) for row in ["ab", "bb", "bb", "xx", "xx"]]
        chosen = tme(np.array(["a", "b"]), votes, pd.Series(["s", "s"]))
        self.assertEqual(chosen.tolist(), ["b", "b"])
        with self.assertRaises(ValueError):
            align(pd.Series([1, 2], index=["a", "a"]), pd.Index(["a", "b"]))
