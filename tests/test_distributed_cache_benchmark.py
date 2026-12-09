import unittest
from unittest.mock import patch
from lumen.distributed_cache_benchmark import Router, workload, correct, summarize, args_for, erase, PORTS

class DistributedCacheTests(unittest.TestCase):
    def test_round_robin(self):
        r=Router("round_robin")
        self.assertEqual([r.choose("x") for _ in range(4)],[0,1,0,1])
    def test_affinity_online(self):
        r=Router("cache_aware")
        a=r.choose("A"); r.record(a,"A")
        b=r.choose("B"); r.record(b,"B")
        self.assertNotEqual(a,b)
        self.assertEqual(r.choose("A"),a)
        c=r.choose("C"); r.record(c,"C")
        self.assertNotIn("A" if c==a else "B",r.resident)
    def test_workload(self):
        tasks=workload()
        self.assertEqual(len(tasks),12)
        self.assertEqual(len({t["id"] for t in tasks}),12)
        self.assertEqual(len({t["expected"] for t in tasks}),12)
        self.assertEqual(tasks,workload())
    def test_quality(self):
        for v in ("17"," 17. "):
            self.assertTrue(correct(v,"17"))
        for v in ("117","17 or 18","17.0","Answer: 17",""):
            self.assertFalse(correct(v,"17"))
    def test_private_flags(self):
        a=args_for("server","model",PORTS[0])
        for k,v in (("--host","127.0.0.1"),("-np","1"),("-c","1024"),("--cache-ram","0")):
            self.assertEqual(a[a.index(k)+1],v)
    def test_reset(self):
        with patch("lumen.distributed_cache_benchmark.request",return_value={"id_slot":0,"n_erased":7}):
            self.assertEqual(erase(PORTS[0]),7)
        with patch("lumen.distributed_cache_benchmark.request",return_value={"id_slot":1,"n_erased":7}):
            with self.assertRaises(ValueError):
                erase(PORTS[0])
    def fixture(self):
        return [dict(round=i,mode=m,id="x",node=0,tokens=[1],content="17",stop_type="limit",
                     correct=True,wall_seconds=t,prompt_processed=n,prompt_reused=c)
                for i in range(2) for m,t,n,c in (("round_robin",10,100,0),("cache_aware",6,40,60))]
    def test_gate(self):
        rows=self.fixture()
        self.assertTrue(summarize(rows,[{"id":"x"}])["pilot_gate"])
        rows[-1]["correct"]=False
        self.assertFalse(summarize(rows,[{"id":"x"}])["pilot_gate"])
    def test_no_gain_or_missing(self):
        rows=self.fixture()
        rows[-1]["wall_seconds"]=11
        self.assertFalse(summarize(rows,[{"id":"x"}])["pilot_gate"])
        with self.assertRaises(ValueError):
            summarize(rows[:-1],[{"id":"x"}])
