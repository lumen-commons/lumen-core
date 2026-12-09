import unittest
from contextlib import ExitStack
from lumen.simulated_nodes import SimCache, node, summarize
from lumen.distributed_cache_benchmark import workload
from lumen.token_benchmark import request

class SimNodeTests(unittest.TestCase):
    def test_extract_and_reuse(self):
        a,b=[t for t in workload() if t["group"]=="archive"][:2]
        c=SimCache()
        r=c.complete(a["prompt"])
        self.assertEqual(r["content"],a["expected"])
        self.assertEqual(r["units_reused"],0)
        s=c.complete(b["prompt"])
        self.assertEqual(s["content"],b["expected"])
        self.assertGreater(s["units_reused"],0)
        self.assertLess(s["units_processed"],r["units_processed"])
        self.assertGreater(c.reset(),0)
        self.assertEqual(c.complete(b["prompt"])["units_reused"],0)
    def test_invalid(self):
        with self.assertRaises(ValueError):
            SimCache().complete("unknown")
    def test_process_isolation(self):
        t=workload()[0]
        with ExitStack() as stack:
            a,pa=stack.enter_context(node())
            b,pb=stack.enter_context(node())
            self.assertNotEqual(a,b)
            self.assertNotEqual(pa,pb)
            first=request(a,"complete",{"prompt":t["prompt"]},timeout=5)
            second=request(b,"complete",{"prompt":t["prompt"]},timeout=5)
            self.assertEqual(first["units_reused"],0)
            self.assertEqual(second["units_reused"],0)
            self.assertGreater(request(a,"complete",{"prompt":t["prompt"]},timeout=5)["units_reused"],0)
            request(a,"reset",{},timeout=5)
            self.assertGreater(request(b,"complete",{"prompt":t["prompt"]},timeout=5)["units_reused"],0)
            self.assertEqual(request(a,"complete",{"prompt":t["prompt"]},timeout=5)["units_reused"],0)
    def test_incomplete(self):
        with self.assertRaises(ValueError):
            summarize([],["a"])
