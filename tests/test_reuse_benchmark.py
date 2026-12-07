import unittest
from lumen.reuse_benchmark import Affinity, MODES, workload, server_args, summarize, metric

class ReuseTests(unittest.TestCase):
    def test_affinity_online_lru(self):
        a=Affinity()
        self.assertEqual([a.choose(x) for x in "ABACBA"], [0,1,0,1,0,1])
        self.assertEqual(len(a.keys),2)
    def test_workload(self):
        rows=workload()
        self.assertEqual(len(rows),12)
        self.assertEqual(len({x[0] for x in rows}),12)
        self.assertEqual({x[1] for x in rows},{"A","B","C"})
        for group in "ABC":
            self.assertEqual(len({x[2].split("\nQuestion")[0] for x in rows if x[1]==group}),1)
    def test_equal_resources(self):
        a=server_args("s","m",18731,2)
        for flag,value in (("-np","2"),("-c","2048"),("--cache-ram","0"),("--spec-type","none")):
            self.assertEqual(a[a.index(flag)+1],value)
        self.assertIn("--no-cache-idle-slots",a)
    def fixture(self):
        rows=[]
        for r in range(3):
            for m,sec,n,c in (("cold",10,100,0),("native",8,80,20),("affinity",6,60,40)):
                rows.append(dict(round=r,mode=m,id="x",tokens=[1],content="x",stop_type="limit",
                    wall_seconds=sec,prompt_processed=n,prompt_reused=c,prompt_ms=1,decode_ms=1))
        return rows
    def test_gates(self):
        r=summarize(self.fixture(),[],["x"])
        self.assertTrue(r["cold_repeatable"])
        self.assertTrue(r["modes"]["native"]["native_or_reuse_gate"])
        self.assertTrue(r["modes"]["affinity"]["affinity_incremental_gate"])
        self.assertIsNone(r["modes"]["affinity"]["server_cpu_seconds"])
    def test_mismatch_and_unfair_reference(self):
        rows=self.fixture()
        rows[-1]["tokens"]=[2]
        self.assertFalse(summarize(rows,[],["x"])["modes"]["affinity"]["affinity_incremental_gate"])
        rows=self.fixture()
        rows[0]["prompt_reused"]=1
        self.assertFalse(summarize(rows,[],["x"])["modes"]["native"]["native_or_reuse_gate"])
    def test_no_incremental_win(self):
        rows=self.fixture()
        for row in rows:
            if row["mode"]=="affinity":
                row["wall_seconds"]=8
        self.assertFalse(summarize(rows,[],["x"])["modes"]["affinity"]["affinity_incremental_gate"])
    def test_missing_counter(self):
        for v in (None,True,-1,1.2):
            with self.assertRaises(ValueError):
                metric({"prompt_n":v},"prompt_n")
    def test_incomplete(self):
        with self.assertRaises(ValueError):
            summarize(self.fixture()[:-1],[],["x"])
