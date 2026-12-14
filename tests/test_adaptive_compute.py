import unittest
from lumen.adaptive_compute import Sample, evaluate, fit, generate, run


class AdaptiveComputeTests(unittest.TestCase):
    def test_reproducible(self):
        self.assertEqual(generate(10, 4), generate(10, 4))

    def test_missing_group_abstains(self):
        self.assertEqual(fit([])[0], {0: None, 1: None, 2: None})

    def test_insufficient_evidence_abstains(self):
        self.assertIsNone(fit([Sample(0, (True,)*3, (1, 2, 3))])[0][0])

    def test_abstention_counts_as_failure(self):
        result = evaluate([Sample(0, (True,)*3, (1, 2, 3))], {})
        self.assertEqual(result['success_rate'], 0)
        self.assertEqual(result['abstentions'], 1)
        self.assertIsNone(result['energy_per_success'])

    def test_selects_least_cost_eligible(self):
        rows = [Sample(0, (False, True, True), (1, 2, 3))]*2000
        self.assertEqual(fit(rows)[0][0], 1)

    def test_shift_exposes_failure(self):
        result = run()
        self.assertGreater(result['holdout']['adaptive']['success_rate'], .95)
        self.assertLess(result['shifted_holdout']['adaptive']['success_rate'], .95)


if __name__ == '__main__':
    unittest.main()
