import tempfile
import unittest
from pathlib import Path
from lumen.federated_semantic import demo, prepare, layout, verify, DOCUMENTS, QUERIES, EXPECTED

def fixture_encode(texts):
    doc_texts=[d["title"]+". "+d["text"] for d in DOCUMENTS]
    out=[]
    for text in texts:
        i=doc_texts.index(text) if text in doc_texts else next(j for j,d in enumerate(DOCUMENTS) if d["id"]==EXPECTED[QUERIES.index(text)])
        out.append([float(j==i) for j in range(len(DOCUMENTS))])
    return out

class FederationTests(unittest.TestCase):
    def test_persistence_federation_and_outages(self):
        with tempfile.TemporaryDirectory() as td:
            r=demo(Path(td),DOCUMENTS,fixture_encode,{"fixture":1},5,QUERIES,EXPECTED)
            self.assertEqual(r["initial_cache"]["documents_encoded"],5)
            self.assertEqual(r["cache_replay"]["documents_encoded"],0)
            self.assertTrue(r["all_full_coverage_scenarios_match_exact"])
            self.assertTrue(r["two_peer_loss_disclosed"])
            self.assertTrue(all(x["expected_top1"] for x in r["scenarios"]["one_offline"]))
    def test_tampering_and_model_change(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td)
            e,_=prepare(root,DOCUMENTS,fixture_encode,{"fixture":1},5)
            _,m=layout(root,e,5,{"fixture":1})
            self.assertTrue(verify(e[0],0,m,5))
            self.assertFalse(verify(e[0],2,m,5))
            altered={"record":dict(e[0]["record"],text="tampered"),"vector":e[0]["vector"]}
            self.assertFalse(verify(altered,0,m,5))
            changed={"record":e[0]["record"],"vector":e[1]["vector"]}
            self.assertFalse(verify(changed,0,m,5))
            _,stats=prepare(root,DOCUMENTS,fixture_encode,{"fixture":2},5)
            self.assertEqual(stats["documents_encoded"],5)
            for path in (root/"cache").glob("*.json"):
                path.write_text("corrupt",encoding="utf-8")
            _,stats=prepare(root,DOCUMENTS,fixture_encode,{"fixture":1},5)
            self.assertEqual(stats["documents_encoded"],5)
