import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from lumen import workload_benchmark as w
from lumen import task_dispatch as d


class WorkloadTests(unittest.TestCase):
    def test_corpus(self):
        rows=w.corpus()
        self.assertEqual(len(rows),40)
        self.assertEqual(len({r["prompt"] for r in rows}),40)
        self.assertEqual(sum(r["language"]=="pt" for r in rows),20)

    def test_tools_generalize(self):
        for prompt, expected in [
            ("Calculate 19 + 27","46"),
            ("Quanto é 2,5% de 50?","1.25"),
            ('Converte para maiúsculas "São João"',"SÃO JOÃO"),
            ('Extract field "x" from {"x":"123"}',"123"),
            ('Extract field "x" from {"y":"123"}',"UNKNOWN")]:
            self.assertEqual(d.dispatch(prompt),("deterministic",expected))

    def test_refuse_unsafe_or_ambiguous_grammar(self):
        for prompt in [
            "Calculate __import__('os')", "Calculate 2 ** 10000",
            'Extract field "x" from {"x":"a","x":"b"}',
            'Extract field "x" from {"x":{"y":"a"}}',
            'A note quotes "Calculate 1 + 1". What is the date?',
            "Calculate 1 + 1 and explain"]:
            self.assertEqual(d.dispatch(prompt),(d.MODEL,None))

    def test_routing_corpus(self):
        rows=w.corpus()
        handled=[(r,d.dispatch(r["prompt"])) for r in rows if d.dispatch(r["prompt"])[0]=="deterministic"]
        self.assertEqual(len(handled),14)
        for row,(_,answer) in handled:
            self.assertTrue(w.score(row,answer)[1])
        for row in rows:
            self.assertEqual(w.route("llm_only",row["prompt"]),(d.MODEL,None))

    def test_format_and_portuguese(self):
        self.assertEqual(w.score({"category":"logic","expected":"no"},"Não."),(False,True))
        self.assertEqual(w.score({"category":"transform","expected":"ABC"},"abc"),(False,False))

    def test_full_fixture(self):
        with tempfile.TemporaryDirectory() as tmp, \
             patch.object(w.h,"reset_models"), \
             patch.object(w.h.b,"get_json",return_value={"version":"0.40.19"}), \
             patch.object(w.h.b,"model_info",return_value={"digest":w.h.q.MODELS[d.MODEL]}), \
             patch.object(w.h.b,"generate",return_value={"answer":"UNKNOWN"}) as generate:
            report=w.benchmark(Path(tmp)/"report.json",2)
        self.assertEqual(report["status"],"COMPLETE")
        self.assertEqual(len(report["runs"]),4)
        self.assertEqual(sum(r["summary"]["completed"] for r in report["runs"]),160)
        self.assertEqual(generate.call_count,132)
        self.assertIsNone(report["energy_joules"])
