import unittest
try:
    import numpy as np
    from lumen.routing_experiment import choose, run, POLICIES
except ImportError as exc:
    if exc.name not in ("numpy", "faiss", "sklearn", "faiss.contrib.e_means"):
        raise
    raise unittest.SkipTest("Optional routing research dependencies not installed")


class RoutingTests(unittest.TestCase):
    def test_hard_filters_and_fallback(self):
        features = np.array([[.1,.1,.1,.1],[.2,.95,.1,.1],[.1,.1,.1,.1],
                             [.1,.1,.1,.1],[.4,.2,.1,.1]], dtype=np.float32)
        ids = np.arange(5)
        permitted = np.array([True, True, False, True, True])
        awake = np.array([True, True, True, False, True])
        index = {"centers": features[[0,1,4]], "labels": np.array([0,1,0,0,2])}
        for p in POLICIES:
            chosen, checks, scores, _ = choose(p, ids, permitted, awake, features,
                                               np.random.default_rng(42), 0, index)
            self.assertEqual(set(chosen), {0,4})
            self.assertEqual(checks, 5)
            self.assertEqual(len(chosen), len(set(chosen)))
        empty, *_ = choose("lare", ids, permitted, np.zeros(5, dtype=bool), features,
                           np.random.default_rng(42), 0)
        self.assertEqual(empty, [])

    def test_small_paired_benchmark(self):
        report = run(nodes=256, requests=10, seeds=(42,), k=4)
        self.assertEqual(len(report["trials"]), 24)
        self.assertIsNone(report["energy_wh"])
        self.assertFalse(report["real_network_validated"])
        for row in report["trials"]:
            self.assertEqual(row["eligibility_violations"], 0)
            self.assertLessEqual(row["completed"], 10)
            self.assertLessEqual(row["attempts"], 30)
            self.assertEqual(row["delivered_payload_bytes"], row["completed"]*65536)
            self.assertGreaterEqual(row["total_router_cpu_seconds"], row["decision_cpu_seconds"])
