from itertools import combinations
import unittest
from lumen.adaptive_replication import (
    NODES, candidates, choose_adaptive, evaluate, run, trace
)


class AdaptiveTests(unittest.TestCase):
    def test_domain_floor(self):
        for copies in (3, 4, 5):
            for p in candidates(copies):
                self.assertEqual(len({n // 2 for n in p}), copies)
                for a, b in combinations(range(5), 2):
                    online = sum(1 << n for n in range(NODES)
                                 if n // 2 not in (a, b))
                    self.assertEqual(evaluate([p], [online])["mean_availability"], 1)

    def test_train_target_and_fail_closed(self):
        good, met = choose_adaptive([(1 << NODES) - 1] * 100)
        self.assertTrue(met)
        self.assertEqual(len(good[0]), 3)
        fallback, met = choose_adaptive([0] * 100)
        self.assertFalse(met)
        self.assertEqual(len(fallback[0]), 5)
        self.assertFalse(evaluate(fallback, [0] * 100)["all_objects_meet_target"])

    def test_reproducibility_and_no_energy_claim(self):
        self.assertEqual(trace(42, 100, .1, .2), trace(42, 100, .1, .2))
        a = run(100, 100)
        self.assertEqual(a, run(100, 100))
        self.assertIsNone(a["energy_wh"])
        self.assertFalse(a["real_world_availability_validated"])
        for scenario in a["results"].values():
            p = scenario["policies"]
            self.assertLessEqual(p["adaptive"]["stored_payload_bytes"],
                                 p["fixed_5"]["stored_payload_bytes"])
            self.assertGreaterEqual(p["adaptive"]["min_distinct_domains"], 3)
            self.assertEqual(p["fixed_3"]["object_slot_observations"],
                             p["adaptive"]["object_slot_observations"])
