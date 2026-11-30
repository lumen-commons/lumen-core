import unittest
from lumen.resilient_routing import Router
from lumen.federated_semantic import digest

class RouterTests(unittest.TestCase):
    def test_outage_and_recovery(self):
        entries=[{"record":{"id":str(i),"text":str(i)},"vector":[1.0,0.0]}
                 for i in range(3)]
        manifest={e["record"]["id"]:{"record_sha256":digest(e["record"]),
                    "vector_sha256":digest(e["vector"]),"peers":[i,(i+1)%3]}
                  for i,e in enumerate(entries)}
        offline=set()
        now=[0.0]
        def transport(i,port,q,k,timeout):
            if i in offline:
                raise TimeoutError("simulated failure")
            return [e for e in entries if i in manifest[e["record"]["id"]]["peers"]][:k]
        r=Router([1,2,3],manifest,2,transport=transport,clock=lambda:now[0])
        first=r.search([1.0,0.0],3)
        self.assertEqual(first["inventory_covered"],3)
        self.assertEqual(len(first["attempted_peers"]),2)
        victim=first["responding_peers"][0]
        offline.add(victim)
        # Select the same pair deterministically before injecting fault.
        for i,p in enumerate(r.peers):
            p.ewma=.001 if i in first["responding_peers"] else .05
        failed=r.search([1.0,0.0],3)
        self.assertEqual(failed["inventory_covered"],3)
        self.assertIn(victim,failed["failed_this_query"])
        warm=r.search([1.0,0.0],3)
        self.assertNotIn(victim,warm["attempted_peers"])
        self.assertEqual(warm["results"],first["results"])
        offline.clear()
        now[0]=3.0
        recovered=r.search([1.0,0.0],3)
        self.assertIn(victim,recovered["recovered_peers"])
        self.assertEqual(recovered["inventory_covered"],3)
        offline.update([0,1])
        partial=r.search([1.0,0.0],3)
        self.assertTrue(partial["degraded"])
        self.assertEqual(partial["inventory_covered"],2)

    def test_rejects_tampered_peer(self):
        e={"record":{"id":"a","text":"good"},"vector":[1.0,0.0]}
        m={"a":{"record_sha256":digest(e["record"]),"vector_sha256":digest(e["vector"]),"peers":[0,1]}}
        def transport(i,*args):
            return [e if i else {"record":{"id":"a","text":"bad"},"vector":[1.0,0.0]}]
        r=Router([1,2],m,2,transport=transport)
        a=r.search([1.0,0.0])
        self.assertEqual(a["rejected_responses"],1)
        self.assertEqual(a["inventory_covered"],1)
        self.assertEqual(a["results"][0]["record"],e["record"])
