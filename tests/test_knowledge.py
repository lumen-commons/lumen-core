import unittest
from lumen.knowledge_search import run

class KnowledgeTests(unittest.TestCase):
    def test_federated_search(self):
        r = run()
        self.assertEqual(r["normal_top1_correct"], 5)
        self.assertEqual(r["outage_top1_correct"], 5)
        self.assertTrue(r["outage_disclosed"])
        self.assertTrue(r["unknown_query_abstained"])
        self.assertTrue(r["hash_mismatch_rejected"])
        self.assertFalse(r["llm_generation"])
