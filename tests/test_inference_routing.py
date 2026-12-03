import unittest
from lumen import inference_routing as r


class RoutingTests(unittest.TestCase):
    def test_seed_reproducibility(self):
        c = r.SCENARIOS["locality_light"]
        self.assertEqual(r.make_trace(7, 20, c), r.make_trace(7, 20, c))

    def test_cache_service(self):
        req = r.Request(0, 1, 3, False, (1, 1), (False, False))
        self.assertLess(r.service_ms(r.PROFILES["windows"], req, True),
                        r.service_ms(r.PROFILES["windows"], req, False))

    def test_long_ignores_cache(self):
        req = r.Request(0, 1, 54, True, (1, 1), (False, False))
        self.assertEqual(r.service_ms(r.PROFILES["ubuntu"], req, True),
                         r.service_ms(r.PROFILES["ubuntu"], req, False))

    def test_round_robin_and_accounting(self):
        c = r.SCENARIOS["locality_light"]
        trace = r.make_trace(3, 11, c)
        result = r.simulate(trace, c, "round_robin")
        self.assertEqual(result["node_counts"], [6, 5])
        self.assertEqual(result["requests"], 11)
        self.assertGreaterEqual(result["mean_queue_ms"], 0)

    def test_no_locality(self):
        c = r.SCENARIOS["no_locality"]
        trace = r.make_trace(3, 100, c)
        for p in r.POLICIES:
            self.assertEqual(r.simulate(trace, c, p)["cache_hit_rate"], 0)

    def test_hidden_eviction(self):
        c = dict(r.SCENARIOS["locality_light"], eviction=1)
        trace = [r.Request(i * 1000, 1, 3, False, (1, 1), (True, True)) for i in range(3)]
        self.assertEqual(r.simulate(trace, c, "adaptive")["cache_hit_rate"], 0)

    def test_adaptive_prefers_warm_slower_node(self):
        # Short first request chooses Windows; second cold request would favor Ubuntu.
        c = dict(r.SCENARIOS["locality_light"], network=(0, 240))
        trace = [r.Request(0, 1, 2, False, (1, 1), (False, False)),
                 r.Request(1000, 1, 4, False, (1, 1), (False, False))]
        result = r.simulate(trace, c, "adaptive")
        self.assertEqual(result["node_counts"], [2, 0])
        self.assertEqual(result["cache_hit_rate"], .5)
        self.assertEqual(r.simulate(trace, c, "queue_aware_no_cache")["node_counts"], [1, 1])

    def test_report_all_scenarios_and_baselines(self):
        report = r.benchmark(2, 20)
        self.assertEqual(report["status"], "SIMULATION_ONLY")
        self.assertEqual(set(report["scenarios"]), set(r.SCENARIOS))
        for s in report["scenarios"].values():
            self.assertEqual(set(s["summary"]), set(r.POLICIES))
            self.assertEqual(len(s["trials"]), 2)
