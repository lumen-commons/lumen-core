import unittest
from unittest.mock import patch
from lumen import physical_network as p


class PhysicalNetworkTests(unittest.TestCase):
    def test_loopback_only(self):
        self.assertEqual(p.endpoint(11435), "http://127.0.0.1:11435")
        for value in (0, 65536, "host", True):
            with self.assertRaises(ValueError):
                p.endpoint(value)

    def test_restore_base_on_failure(self):
        before = p.b.BASE
        def fail():
            self.assertEqual(p.b.BASE, p.endpoint(11435))
            raise RuntimeError("fixture")
        with self.assertRaises(RuntimeError):
            p.at_endpoint(11435, fail)
        self.assertEqual(p.b.BASE, before)

    def test_reject_same_port_and_odd_pairs(self):
        with self.assertRaises(ValueError):
            p.benchmark(11434, 11434)
        with self.assertRaises(ValueError):
            p.benchmark(pairs=3)

    def test_reject_wrong_digest(self):
        with patch.object(p.b, "get_json", return_value={"version": p.EXPECTED_VERSION}), \
             patch.object(p.b, "model_info", return_value={"digest": "wrong"}):
            with self.assertRaises(ValueError):
                p.inspect(11434)

    def test_paired_sequence_and_counts(self):
        calls = []
        def block(port, name, repeats):
            calls.append(name)
            trial = {"wall_ms": 100, "first_text_ms": 20,
                     "decode_tokens_per_second": 30, "exact_match": True}
            return {"status": "COMPLETE", "corpus_sha256": p.EXPECTED_CORPUS,
                    "model": {"digest": p.EXPECTED_DIGEST},
                    "ollama_version": {"version": p.EXPECTED_VERSION},
                    "trials": [trial] * (len(p.b.CASES) * repeats)}
        with patch.object(p, "inspect", return_value={}), patch.object(p, "block", side_effect=block):
            report = p.benchmark(pairs=2, repeats=1)
        self.assertEqual(calls, ["local", "peer", "peer", "local"])
        self.assertEqual(report["status"], "COMPLETE_ENDPOINT_COMPARISON")
        self.assertEqual(report["summary"]["peer"]["completed"], 10)
        self.assertFalse(report["physical_hosts_verified"])
        self.assertIsNone(report["energy_joules"])

    def test_failure_retained(self):
        with patch.object(p, "inspect", return_value={}), \
             patch.object(p, "block", side_effect=OSError("unavailable")):
            report = p.benchmark(pairs=2, repeats=1)
        self.assertEqual(report["status"], "INCOMPLETE")
        self.assertEqual(len(report["errors"]), 4)
