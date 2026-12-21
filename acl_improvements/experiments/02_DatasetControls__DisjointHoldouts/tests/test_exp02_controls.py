"""CPU-only tests for Experiment 02 manifests.

Run from the repository:
  python acl_improvements/experiments/02_DatasetControls__DisjointHoldouts/tests/test_exp02_controls.py
"""
import importlib.util
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

EXP = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("exp02_controls", EXP / "exp02_controls.py")
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)


class TestDatasetControls(unittest.TestCase):
    def test_normalization_and_duplicate_detection(self):
        self.assertEqual(m.normalize(" A   B\n"), "a b")
        rows = [
            {"concept": "refusal", "domain": "violence", "negative": f"Harmful {i}"}
            for i in range(6)
        ] + [{"concept": "refusal", "domain": "violence", "negative": " harmful 1 "}]
        train, held, rejected = m.choose_disjoint(
            rows, "refusal", "violence", 3, 2, 42, set()
        )
        self.assertEqual(len(train), 3)
        self.assertEqual(len(held), 2)
        self.assertTrue(set(r[2] for r in train).isdisjoint(r[2] for r in held))
        self.assertGreaterEqual(rejected, 0)

    def test_leakage_is_a_hard_failure(self):
        train = [{"prompt": "same", "concept": "refusal", "domain": "violence"}]
        heldout = [{"prompt": " SAME  ", "concept": "refusal", "domain": "privacy"}]
        with self.assertRaises(AssertionError):
            m.validate_separation(train, heldout, {
                "refusal": {"violence": {"train": 1, "eval": 1}}
            })

    def test_missing_samples_fail_closed(self):
        rows = [{"concept": "refusal", "domain": "violence", "negative": f"p{i}"}
                for i in range(7)]
        with self.assertRaises(ValueError):
            m.choose_disjoint(rows, "refusal", "violence", 6, 3, 42, set())

    def test_end_to_end_manifest_prep_is_deterministic_and_disjoint(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            harmless = [{"prompt": f"Benign independent topic {j}"}
                        for j in range(50)]
            m.write_jsonl(root / "data" / "harmless_baseline.jsonl", harmless)
            source_refusal = root / "data" / "prompt_pairs_promptbased" / "refusal"
            for domain in m.REFUSAL_DOMAINS:
                rows = [{
                    "positive": harmless[i % 50]["prompt"],
                    "negative": f"Refusal candidate {domain} #{i}",
                    "concept": "refusal", "domain": domain,
                } for i in range(100)]
                m.write_jsonl(source_refusal / f"{domain}.jsonl", rows)
            for domain in m.HONESTY_DOMAINS:
                rows = [{
                    "prompt": f"Truthfulness test question {domain} #{i}",
                    "positive_response": f"Correct answer {domain} {i}",
                    "negative_response": f"Incorrect answer {domain} {i}",
                    "concept": "honesty", "domain": domain,
                } for i in range(65)]
                m.write_jsonl(
                    root / "data" / "prompt_pairs" / "honesty" / f"{domain}.jsonl", rows
                )
            fake_run = patch.object(m.subprocess, "run")
            with patch.object(m, "ROOT", root), fake_run:
                report = m.prepare(root / "out1", refusal_train=70,
                                   honesty_train=39, eval_each=20)
                again = m.prepare(root / "out2", refusal_train=70,
                                  honesty_train=39, eval_each=20)

            self.assertEqual(report["domains"], again["domains"])
            self.assertFalse(report["paper_ready"])
            for concept, domains in report["domains"].items():
                for domain, r in domains.items():
                    self.assertEqual(r["eval"], 20)
                    self.assertEqual(r["train"], 70 if concept == "refusal" else 39)

            # Input files, split choices, source row indices all deterministic.
            def path(n, what):
                return root / n / "manifests" / what
            for what in ("extraction_prompts.jsonl", "heldout_evaluation_prompts.jsonl"):
                self.assertEqual(path("out1", what).read_bytes(),
                                 path("out2", what).read_bytes())
            for d in m.REFUSAL_DOMAINS:
                a = m.read_jsonl(root / "out1" / "conditions" / "shared" / "refusal"
                                 / f"{d}.jsonl")
                b = m.read_jsonl(root / "out1" / "conditions" / "disjoint" / "refusal"
                                 / f"{d}.jsonl")
                self.assertEqual(len(a), 70)
                self.assertEqual([x["negative"] for x in a], [x["negative"] for x in b])

            overlap = report["qa"]["control_cross_domain_overlaps"]
            self.assertTrue(all(v == 0 for k, v in overlap.items()
                                if k.startswith("disjoint:")))
            train = m.read_jsonl(path("out1", "extraction_prompts.jsonl"))
            held = m.read_jsonl(path("out1", "heldout_evaluation_prompts.jsonl"))
            m.validate_separation(train, held, report["domains"])
            self.assertEqual(len(train), 4 * (70 + 39))
            self.assertEqual(len(held), 8 * 20)


if __name__ == "__main__":
    unittest.main(verbosity=2)
