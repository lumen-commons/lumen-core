import unittest
from lumen.earth_benchmark import run
from lumen.wall_energy import analyze


class EarthTests(unittest.TestCase):
    def test_matched_workload(self):
        report = run(repeats=2, requests=3)
        self.assertFalse(report["energy_measured"])
        self.assertFalse(report["fault_domain_equivalence"])
        self.assertFalse(report["environmental_superiority_established"])
        self.assertEqual(len(report["trials"]), 4)
        for pair in range(2):
            rows = [r for r in report["trials"] if r["pair"] == pair]
            for key in ("stored_payload_bytes", "uploaded_payload_bytes",
                        "downloaded_payload_bytes", "verified", "requests"):
                self.assertEqual(rows[0][key], rows[1][key])
            self.assertEqual({r["server_processes"] for r in rows}, {1, 3})
            self.assertEqual(rows[0]["verified"], 3)
            self.assertIsNone(rows[0]["energy_wh"])

    def test_meter_math_synthetic_only(self):
        fixture = {"measurement_kind": "external_wall_meter", "meter_id": "test fixture",
                   "hardware": "synthetic", "workload_id": "test", "boundary": "test",
                   "measurement_date_utc": "test", "verified_requests": 1000,
                   "idle": {"seconds": 3600, "start_wh": 0, "end_wh": 20},
                   "active": {"seconds": 1800, "start_wh": 20, "end_wh": 35},
                   "carbon_factor_gco2e_per_kwh": 200, "carbon_factor_source": "test only"}
        result = analyze(fixture)
        self.assertEqual(result["incremental_wh"], 5)
        self.assertEqual(result["estimated_incremental_gco2e"], 1)
        self.assertFalse(result["environmental_superiority_established"])
        fixture["active"]["end_wh"] = 19
        with self.assertRaises(ValueError):
            analyze(fixture)
