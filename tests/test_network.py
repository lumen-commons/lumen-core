import unittest
from lumen.network_experiment import run

class NetworkTests(unittest.TestCase):
    def test_outages_corruption_repair(self):
        result = run()
        self.assertEqual(result["recovery_attempts"], 300)
        self.assertEqual(result["correct_recoveries"], 300)
        self.assertTrue(result["corruption_detected"])
        self.assertTrue(result["corruption_recovery"])
        self.assertTrue(result["repair_verified"])
        self.assertIsNone(result["energy_wh"])
