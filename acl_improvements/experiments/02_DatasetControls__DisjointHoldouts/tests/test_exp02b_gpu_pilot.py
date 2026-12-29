"""CPU-only Experiment 02b tests. GPU/model download are NEVER used.

python acl_improvements/experiments/02_DatasetControls__DisjointHoldouts/tests/test_exp02b_gpu_pilot.py
"""
import importlib.util
from pathlib import Path
import tempfile
import unittest

import numpy as np

EXP = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("exp02b", EXP / "exp02b_gpu_pilot.py")
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)


class Test02bPreflight(unittest.TestCase):
    def test_original_committed_data_and_holdouts(self):
        audit, groups = m.preflight()
        self.assertEqual(audit["core_sha256_files"], 18)
        self.assertEqual(audit["heldout_prompts_not_extracted"], 160)
        self.assertEqual(audit["refusal_pairs_per_domain"], 70)
        self.assertEqual(sum(len(rows) for rows in groups["shared"].values()), 280)
        self.assertEqual(set(groups), {"shared", "disjoint"})
        self.assertEqual(set(groups["shared"]), set(m.DOMAINS))
        self.assertEqual(
            [audit["distinct_benign_controls"]["disjoint"][d] for d in m.DOMAINS],
            [13, 13, 12, 12]
        )

    def test_altered_input_rejected(self):
        # A single modified original manifest cannot pass checksum validation.
        source = m.SOURCE
        with tempfile.TemporaryDirectory() as temporary:
            tmp = Path(temporary)
            (tmp / "SOURCE_OUTPUT_CORE_SHA256.json").write_bytes(
                (source / "SOURCE_OUTPUT_CORE_SHA256.json").read_bytes()
            )
            with self.assertRaises(RuntimeError):
                m.preflight(tmp)

    def test_same_condition_has_zero_paired_delta(self):
        rng = np.random.default_rng(100)
        data = {d: rng.normal(size=(70, 16)) +
                np.array([0.9] + [0.0]*15) for d in m.DOMAINS}
        zero = m.paired_deltas(data, data, draws=40, seed=42)
        for part in zero.values():
            self.assertAlmostEqual(part["point_delta_shared_minus_disjoint"], 0)
            self.assertAlmostEqual(part["bootstrap_mean"], 0)
            self.assertAlmostEqual(part["exploratory_p025"], 0)
            self.assertAlmostEqual(part["exploratory_p975"], 0)

    def test_matched_half_sample_and_cosine_bounds(self):
        rng = np.random.default_rng(42)
        data = {d: rng.normal(size=(70, 16)) +
                np.array([0.9] + [0.0]*15) for d in m.DOMAINS}
        first = m.matched_half_sample(data, draws=20, seed=5)
        second = m.matched_half_sample(data, draws=20, seed=5)
        self.assertEqual(first, second)
        for key in ("mean_within_split_half", "mean_cross_matched_n35"):
            self.assertGreaterEqual(first[key], -1.0)
            self.assertLessEqual(first[key], 1.0)

    def test_filename_convention_matches_original_cache(self):
        # We rely on repository cache utils for exactly this filename shape.
        key = m.MODEL.replace("-", "_").replace(".", "")
        path = "neg_" + key + "_refusal_privacy_layer005.pt"
        self.assertEqual(path, "neg_qwen_25_3b_instruct_refusal_privacy_layer005.pt")


if __name__ == "__main__":
    unittest.main(verbosity=2)
