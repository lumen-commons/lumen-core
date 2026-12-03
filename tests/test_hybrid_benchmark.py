import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from lumen import hybrid_benchmark as h


class HybridTests(unittest.TestCase):
    def test_corpus(self):
        rows = h.corpus()
        self.assertEqual(len(rows), 60)
        self.assertEqual(len({r["id"] for r in rows}), 60)
        self.assertEqual(sum(r["kind"] == "structured" for r in rows), 24)

    def test_deterministic_answers(self):
        for row in h.corpus():
            answer = h.deterministic(row["prompt"])
            if row["kind"] == "structured":
                self.assertEqual(answer, row["expected"], row["id"])
            else:
                self.assertIsNone(answer)

    def test_no_arbitrary_code(self):
        self.assertIsNone(h.deterministic("CALCULATE: __import__('os')\nReturn only the integer."))
        self.assertIsNone(h.deterministic("CALCULATE: 1 ** 99999\nReturn only the integer."))
        self.assertIsNone(h.deterministic("CALCULATE: 1234567 + 1\nReturn only the integer."))

    def test_route_no_expected(self):
        for row in h.corpus():
            engine, answer = h.route("hybrid", row["category"], row["prompt"])
            self.assertEqual(engine == "deterministic", row["kind"] == "structured")
            self.assertEqual(h.route("small_only", row["category"], row["prompt"]), (h.SMALL, None))

    def test_scoring(self):
        self.assertEqual(h.score({"kind":"natural","expected":"yes"}, "Yes."), (False, True))
        self.assertEqual(h.score({"kind":"structured","expected":"ABC"}, "abc"), (False, False))

    def test_other_loaded_model_is_not_stopped(self):
        with patch.object(h.b, "get_json", return_value={"models":[{"digest":"other"}]}), \
             patch.object(h.q, "unload") as stop:
            with self.assertRaises(RuntimeError):
                h.reset_models()
            stop.assert_not_called()

    def test_full_fixture(self):
        def generate(model, prompt, expected):
            self.assertIsNone(expected)
            return {"answer": "UNKNOWN"}
        def get_json(path):
            return {"version":"0.40.19"} if path == "/api/version" else {"models":[]}
        with tempfile.TemporaryDirectory() as d, \
             patch.object(h.b, "get_json", side_effect=get_json), \
             patch.object(h.b, "model_info", side_effect=lambda model: {"digest":h.q.MODELS[model]}), \
             patch.object(h.b, "generate", side_effect=generate), \
             patch.object(h.q, "unload"):
            out = Path(d)/"report.json"
            report = h.benchmark(out)
            self.assertTrue(out.exists())
        self.assertEqual(report["status"], "COMPLETE")
        self.assertEqual(sum(s["completed"] for s in report["summary"].values()), 240)
        self.assertEqual(report["summary"]["hybrid"]["deterministic_requests"], 24)
        self.assertEqual(report["summary"]["hybrid"]["llm_requests"], 36)
        self.assertIsNone(report["energy_joules"])
