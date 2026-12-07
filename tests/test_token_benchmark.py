import unittest
from lumen.token_benchmark import command, parse_completion, summarize

class TokenBenchmarkTests(unittest.TestCase):
    def response(self):
        return {"tokens":[1,2],"content":"ok","truncated":False,"stop_type":"eos",
                "timings":{"predicted_ms":100,"draft_n":4,"draft_n_accepted":2}}
    def test_parse(self):
        self.assertEqual(parse_completion(self.response())["acceptance"],.5)
    def test_missing_draft_metrics_not_invented(self):
        r=self.response()
        r["timings"]={}
        self.assertIsNone(parse_completion(r)["acceptance"])
    def test_bad_output(self):
        for bad in ({"truncated":True},{"tokens":[]},{"stop_type":"none"},
                    {"timings":{"draft_n":1,"draft_n_accepted":2}}):
            with self.assertRaises(ValueError):
                parse_completion({**self.response(),**bad})
    def test_flags(self):
        a=command("server","target","draft","draft",18731,2,1024,4)
        self.assertIn("draft-simple",a)
        self.assertIn("127.0.0.1",a)
        self.assertIn("--spec-draft-threads",a)
        self.assertNotIn("--spec-draft-model",command("s","t",None,"ngram",18731,2,1024,4))
    def rows(self):
        rows=[]
        for i in range(2):
            for mode in ("baseline","ngram"):
                rows.append({"round":i,"mode":mode,"prompt_id":"p","tokens":[1,2],
                             "content":"ok","stop_type":"eos","output_tokens":2,
                             "wall_seconds":2 if mode=="baseline" else 1,
                             "draft_n":0 if mode=="baseline" else 4})
        return rows
    def test_paired_gate(self):
        r=summarize(self.rows(),["baseline","ngram"],2,["p"])
        self.assertTrue(r["modes"]["ngram"]["pilot_speed_gate"])
        self.assertFalse(r["energy_measured"])
    def test_output_mismatch(self):
        rows=self.rows()
        rows[-1]["tokens"]=[3,4]
        self.assertFalse(summarize(rows,["baseline","ngram"],2,["p"])["modes"]["ngram"]["pilot_speed_gate"])
    def test_unstable_reference(self):
        rows=self.rows()
        rows[2]["tokens"]=[3,4]
        self.assertFalse(summarize(rows,["baseline","ngram"],2,["p"])["baseline_repeatable"])
    def test_no_draft_evidence(self):
        rows=self.rows()
        for row in rows:
            row["draft_n"]=None
        self.assertFalse(summarize(rows,["baseline","ngram"],2,["p"])["modes"]["ngram"]["pilot_speed_gate"])
    def test_incomplete(self):
        with self.assertRaises(ValueError):
            summarize(self.rows()[:-1],["baseline","ngram"],2,["p"])
