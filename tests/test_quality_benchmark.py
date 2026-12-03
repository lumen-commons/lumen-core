import unittest
from unittest.mock import patch
from lumen import quality_benchmark as q


class QualityTests(unittest.TestCase):
    def test_corpus(self):
        rows = q.corpus()
        self.assertEqual(len(rows), 100)
        self.assertEqual(len({r["id"] for r in rows}), 100)
        for category in q.CATEGORIES:
            self.assertEqual(sum(r["category"] == category for r in rows), 20)

    def test_balanced_halves(self):
        a, b = q.blocks(q.corpus())
        self.assertEqual(len(a), 50)
        self.assertEqual(len(b), 50)
        self.assertFalse({r["id"] for r in a} & {r["id"] for r in b})
        for category in q.CATEGORIES:
            self.assertEqual(sum(r["category"] == category for r in a), 10)
        self.assertEqual([a,b], q.blocks(q.corpus()))

    def test_scoring(self):
        row = {"category": "logic", "expected": "yes"}
        self.assertEqual(q.score(row, "Yes."), (False, True))
        self.assertEqual(q.score(row, "yes, but no"), (False, False))
        self.assertEqual(q.score({"category": "instruction", "expected": "ABC"}, "abc"), (False, False))
        self.assertEqual(q.score({"category": "instruction", "expected": "ABC"}, "ABC"), (True, True))

    def test_failure_denominator(self):
        row = {"model": list(q.MODELS)[0], "category": "logic", "error": "failed"}
        s = q.summarize(q.corpus(), [row])[row["model"]]["logic"]
        self.assertEqual(s["expected"], 20)
        self.assertEqual(s["completed"], 0)
        self.assertEqual(s["accuracy_all"], 0)

    def test_full_fixture(self):
        def generate(model, prompt, expected):
            return {"answer": expected, "wall_ms": 100, "first_text_ms": 20,
                    "decode_tokens_per_second": 10}
        with patch.object(q.b, "get_json", return_value={"version": "0.40.19"}), \
             patch.object(q.b, "model_info", side_effect=lambda model: {"digest": q.MODELS[model]}), \
             patch.object(q.b, "generate", side_effect=generate), \
             patch.object(q, "unload"):
            report = q.benchmark()
        self.assertEqual(report["status"], "COMPLETE")
        self.assertEqual(len(report["trials"]), 200)
        for model in q.MODELS:
            self.assertEqual(report["summary"][model]["all"]["correct"], 100)
        self.assertIsNone(report["energy_joules"])

    def test_wrong_digest_aborts(self):
        with patch.object(q.b, "get_json", return_value={"version": "0.40.19"}), \
             patch.object(q.b, "model_info", return_value={"digest": "wrong"}):
            self.assertEqual(q.benchmark()["status"], "INCOMPLETE")
