import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from lumen import resident_benchmark as r


class ResidentTests(unittest.TestCase):
    def test_routes(self):
        for row in r.h.corpus():
            for policy, model in (("resident_small", r.h.SMALL), ("resident_large", r.h.LARGE)):
                engine, answer = r.resident_route(policy, row["category"], row["prompt"])
                if row["kind"] == "structured":
                    self.assertEqual((engine, answer), ("deterministic", row["expected"]))
                else:
                    self.assertEqual((engine, answer), (model, None))
            self.assertEqual(r.resident_route("hybrid", row["category"], row["prompt"]),
                             r.h.route("hybrid", row["category"], row["prompt"]))

    def test_variant_preserves_question(self):
        row = next(x for x in r.h.corpus() if x["category"] == "logic")
        prefix = row["prompt"][:-len(r.SUFFIX)]
        for variant in r.VARIANTS:
            self.assertTrue(r.variant_prompt(row["prompt"], variant).startswith(prefix))
        self.assertEqual(r.variant_prompt(row["prompt"], "original"), row["prompt"])
        with self.assertRaises(ValueError):
            r.variant_prompt("unrecognized prompt", "original")

    def test_diagnostic_counts(self):
        with patch.object(r.h, "reset_models"), patch.object(r.h.q, "unload"), \
             patch.object(r.h.b, "generate", return_value={"answer": "UNKNOWN"}):
            result = r.diagnostic(r.h.corpus())
        self.assertEqual(len(result["trials"]), 72)
        self.assertFalse(result["errors"])
        for model in (r.h.SMALL, r.h.LARGE):
            for variant in r.VARIANTS:
                self.assertEqual(result["summary"][model][variant]["abstentions"], 12)
                self.assertEqual(result["summary"][model][variant]["correct"], 0)

    def test_full_fixture(self):
        def generate(model, prompt, expected):
            self.assertIsNone(expected)
            return {"answer": "UNKNOWN"}
        def get_json(path):
            return {"version": "0.40.19"} if path == "/api/version" else {"models": []}
        with tempfile.TemporaryDirectory() as d, \
             patch.object(r.h.b, "get_json", side_effect=get_json), \
             patch.object(r.h.b, "model_info", side_effect=lambda model: {"digest": r.h.q.MODELS[model]}), \
             patch.object(r.h.b, "generate", side_effect=generate), \
             patch.object(r.h.q, "unload"):
            out = Path(d)/"report.json"
            result = r.benchmark(out)
            self.assertTrue(out.exists())
        self.assertEqual(result["status"], "COMPLETE")
        self.assertEqual(len(result["runs"]), 3)
        for run in result["runs"]:
            s = run["summary"]
            self.assertEqual(s["completed"], 60)
            self.assertEqual(s["deterministic_requests"], 24)
            if run["policy"].startswith("resident"):
                self.assertEqual(s["model_switches"], 0)
                self.assertEqual(s["model_activations"], 1)
        self.assertEqual(len(result["prompt_diagnostic"]["trials"]), 72)
        self.assertIsNone(result["energy_joules"])

    def test_wrong_version_aborts(self):
        with tempfile.TemporaryDirectory() as d, \
             patch.object(r.h.b, "get_json", return_value={"version": "wrong"}):
            result = r.benchmark(Path(d)/"report.json")
        self.assertEqual(result["status"], "INCOMPLETE")
        self.assertFalse(result["runs"])
