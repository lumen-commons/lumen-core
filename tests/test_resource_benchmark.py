import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from lumen import resource_benchmark as r


def sample(t,total,idle,available):
    return {"monotonic_s":t,"total_cpu_s":total,"idle_cpu_s":idle,
            "total_phys_bytes":8000,"available_phys_bytes":available}


class ResourceTests(unittest.TestCase):
    def test_cpu_and_ram(self):
        m=r.measure([sample(0,100,80,4000),sample(1,104,82,3000),sample(2,108,84,3500)])
        self.assertEqual(m["host_busy_cpu_seconds"],4)
        self.assertEqual(m["host_cpu_utilization_pct"],50)
        self.assertEqual(m["peak_sampled_used_ram_bytes"],5000)
        self.assertEqual(m["minimum_available_ram_bytes"],3000)

    def test_invalid_counters(self):
        with self.assertRaises(ValueError):
            r.measure([sample(0,100,80,4000),sample(1,104,85,3000)])
        with self.assertRaises(ValueError):
            r.measure([sample(0,100,80,4000)])

    def test_idle_adjustment_and_no_fake_energy(self):
        idle={"metrics":r.measure([sample(0,100,80,4000),sample(2,108,86,4000)])}
        work={"metrics":r.measure([sample(0,100,80,4000),sample(2,108,84,3000)])}
        m=r.compare_idle(work,idle,2,4)
        self.assertEqual(m["idle_adjusted_host_cpu_seconds_estimate"],2)
        self.assertEqual(m["host_busy_cpu_seconds_per_correct"],2)
        self.assertIsNone(m["energy_joules"])
        self.assertIsNone(m["joules_per_correct"])

    def test_observe(self):
        values=iter([sample(0,100,80,4000),sample(1,104,82,3000)])
        result,data=r.observe(lambda:"done",lambda:next(values),interval=60)
        self.assertEqual(result,"done")
        self.assertEqual(data["metrics"]["sample_count"],2)

    def test_fixture(self):
        def observe(action,provider):
            result=action()
            return result,{"metrics":r.measure([sample(0,100,80,4000),sample(2,108,84,3000)])}
        with tempfile.TemporaryDirectory() as tmp, \
             patch.object(r,"observe",side_effect=observe), \
             patch.object(r.time,"sleep"), \
             patch.object(r.w.h,"reset_models"), \
             patch.object(r.w.h.b,"get_json",return_value={"version":"0.40.19"}), \
             patch.object(r.w.h.b,"model_info",return_value={"digest":r.w.h.q.MODELS[r.w.d.MODEL]}), \
             patch.object(r.w.h.b,"generate",return_value={"answer":"UNKNOWN"}):
            report=r.benchmark(Path(tmp)/"report.json",None)
        self.assertEqual(report["status"],"COMPLETE")
        self.assertEqual(len(report["runs"]),4)
        self.assertEqual(sum(run["summary"]["completed"] for run in report["runs"]),160)
        self.assertEqual(report["runs"][0]["policy"],report["runs"][-1]["policy"])
        self.assertIsNone(report["energy_joules"])
