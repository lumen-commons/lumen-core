import unittest
from lumen.risk_aware_routing import calibrate, RiskAwareRouter
from lumen.federated_semantic import digest

class RiskRoutingTests(unittest.TestCase):
    def setUp(self):
        self.inventory=[{"a"},{"a"},{"a"}]
        self.entry={"record":{"id":"a","text":"good"},"vector":[1.0,0.0]}
        self.manifest={"a":{"record_sha256":digest(self.entry["record"]),
            "vector_sha256":digest(self.entry["vector"]),"peers":[0,1,2]}}
        self.kw={"regime":"fixture","protocol":"full-probe-v1","iid_assumed":True}
    def router(self,cal,mode="shadow"):
        return RiskAwareRouter([1,2,3],self.manifest,2,calibration=cal,
            regime="fixture",protocol="full-probe-v1",mode=mode,
            transport=lambda *a:[self.entry])
    def test_requires_assumptions(self):
        with self.assertRaises(ValueError):
            calibrate(self.inventory,[7],regime="r",protocol="p")
    def test_small_sample_is_not_safe(self):
        c=calibrate(self.inventory,[7]*10,**self.kw)
        self.assertFalse(any(g["within_budget"] for g in c["groups"]))
        r=self.router(c,"prefer")
        a=r.search([1.0,0.0])
        self.assertEqual(a["inventory_covered"],1)
        self.assertEqual(a["risk_audit"]["decisions"][0]["status"],"unassessed_fallback")
    def test_correlated_failures_are_counted(self):
        c=calibrate(self.inventory,[7]*990+[0]*10,**self.kw)
        self.assertTrue(all(g["failures"]==10 for g in c["groups"]))
        self.assertFalse(any(g["within_budget"] for g in c["groups"]))
    def test_shadow_and_prefer(self):
        # Synthetic fixture only: peer 0 fails, peer 1 always available.
        c=calibrate(self.inventory,[6]*1000,**self.kw)
        shadow=self.router(c)
        shadow.peers[0].ewma=.001
        shadow.peers[1].ewma=.02
        shadow.peers[2].ewma=.03
        a=shadow.search([1.0,0.0])
        self.assertEqual(a["attempted_peers"],[0])
        self.assertEqual(a["risk_audit"]["decisions"][0]["proposed"],[1])
        r=self.router(c,"prefer")
        r.peers[0].ewma=.001
        r.peers[1].ewma=.02
        r.peers[2].ewma=.03
        a=r.search([1.0,0.0])
        self.assertEqual(a["attempted_peers"],[1])
        self.assertFalse(a["risk_audit"]["risk_guaranteed"])
        r.update_endpoint(1,99)
        a=r.search([1.0,0.0])
        self.assertEqual(a["risk_audit"]["decisions"][0]["status"],"unassessed_fallback")
    def test_context_mismatch(self):
        c=calibrate(self.inventory,[7]*1000,**self.kw)
        with self.assertRaises(ValueError):
            RiskAwareRouter([1,2,3],self.manifest,2,calibration=c,
                regime="different",protocol="full-probe-v1")
    def test_joint_replication(self):
        inv=[{"a"},{"a"},{"b"}]
        c=calibrate(inv,[5,6]*500,**self.kw)
        by={tuple(g["group"]):g for g in c["groups"]}
        self.assertEqual(by[(0,2)]["failures"],500)
        self.assertEqual(by[(0,1,2)]["failures"],0)
        self.assertTrue(by[(0,1,2)]["within_budget"])
