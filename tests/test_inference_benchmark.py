import io
import json
import unittest
from unittest.mock import patch
from lumen import inference_benchmark as b


def transport_for(*objects):
    def transport(path, payload):
        assert path == "/api/generate"
        assert payload["stream"] is True
        return io.BytesIO(b"".join(json.dumps(obj).encode() + b"\n" for obj in objects))
    return transport


class InferenceTests(unittest.TestCase):
    def test_stream_metrics(self):
        clock = iter([0, .1, .5]).__next__
        result = b.generate("test:tag", "test", "42", clock,
                            transport_for({"response": "4"}, {"response": "2"},
                                          {"done": True, "eval_count": 2, "eval_duration": 200000000}))
        self.assertAlmostEqual(result["first_text_ms"], 100)
        self.assertAlmostEqual(result["decode_tokens_per_second"], 10)
        self.assertAlmostEqual(result["wall_tokens_per_second"], 4)
        self.assertTrue(result["exact_match"])

    def test_incomplete_stream(self):
        with self.assertRaises(ValueError):
            b.generate("test:tag", "test", None, transport=transport_for({"response": "x"}))

    def test_invalid_metrics(self):
        with self.assertRaises(ValueError):
            b.generate("test:tag", "test", None, transport=transport_for(
                {"response": "x", "done": True, "eval_count": 1, "eval_duration": 0}))

    def test_server_error(self):
        with self.assertRaises(RuntimeError):
            b.generate("test:tag", "test", None, transport=transport_for({"error": "failed"}))

    def test_quality_mismatch(self):
        result = b.generate("test:tag", "test", "yes", transport=transport_for(
            {"response": "no", "done": True, "eval_count": 1, "eval_duration": 1000}))
        self.assertFalse(result["exact_match"])

    def test_report_and_missing_energy(self):
        def fake_generate(model, prompt, expected):
            return {"first_text_ms": 10, "decode_tokens_per_second": 8, "wall_ms": 20,
                    "exact_match": None if expected is None else True}
        with patch.object(b, "model_info", return_value={"digest": "same"}), \
             patch.object(b, "get_json", return_value={"version": "fixture"}), \
             patch.object(b, "generate", side_effect=fake_generate):
            report = b.run("test:tag", 2, "fixture")
        self.assertEqual(report["status"], "COMPLETE")
        self.assertEqual(report["summary"]["successful_trials"], 10)
        self.assertEqual(report["summary"]["scored_trials"], 8)
        self.assertIsNone(report["joules_per_token"])

    def test_changed_digest(self):
        with patch.object(b, "model_info", side_effect=[{"digest": "a"}, {"digest": "b"}]), \
             patch.object(b, "get_json", return_value={}), \
             patch.object(b, "generate", return_value={"first_text_ms": 1,
                 "decode_tokens_per_second": 1, "wall_ms": 1, "exact_match": True}):
            self.assertEqual(b.run("test:tag", 1, "fixture")["status"], "INCOMPLETE")
