import unittest
import pandas as pd
from lumen.adaptive_compute_llm import prepare,evaluate

class ReplayTests(unittest.TestCase):
    def setUp(self):
        self.models=['cheap','strong']
        self.prices=pd.DataFrame({'model_name':self.models,'input_price_per_1m':[.1,1.], 'output_price_per_1m':[.1,1.]})
    def rows(self,start,n):
        return pd.DataFrame([dict(task_name='fixture',task_id=str(i),query=('easy' if i%2 else 'hard')+f' example {i}',model_name=m,performance=float(m=='strong' or i%2==1),input_tokens=10,output_tokens=10,response_time=1.) for i in range(start,start+n) for m in self.models])
    def test_incomplete_panel(self):
        x=prepare(self.rows(0,10).iloc[:-1],self.prices,self.models); self.assertEqual(len(x['keys']),9); self.assertEqual(x['dropped'],1)
    def test_nullable_task_metadata(self):
        x=self.rows(0,10); x.loc[0,['task_id','task_name']]=None
        self.assertEqual(len(prepare(x,self.prices,self.models)['keys']),10)
    def test_missing_required_identifier(self):
        x=self.rows(0,10); x.loc[0,'query']=None
        with self.assertRaisesRegex(ValueError,'missing required identifiers'): prepare(x,self.prices,self.models)
    def test_bad_score(self):
        x=self.rows(0,10); x.loc[0,'performance']=2
        with self.assertRaises(ValueError): prepare(x,self.prices,self.models)
    def test_replay_disjoint(self):
        tr=prepare(self.rows(0,300),self.prices,self.models); te=prepare(self.rows(280,100),self.prices,self.models)
        r=evaluate(tr,te,self.models); self.assertEqual(r['overlap_removed'],20); self.assertEqual(r['n_test'],80); self.assertEqual(r['results']['reference']['quality'],1.)
    def test_no_test_label_leak(self):
        tr=prepare(self.rows(0,300),self.prices,self.models); te=prepare(self.rows(300,100),self.prices,self.models)
        a=evaluate(tr,te,self.models)['selected']; te['scores'][:]=0
        self.assertEqual(a,evaluate(tr,te,self.models)['selected'])
if __name__=='__main__': unittest.main()
