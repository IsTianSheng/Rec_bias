"""Nontrivial checks of geometry, checkpoint integrity, sampling, and inference."""
from lib import *
import tempfile,unittest
import numpy as np,pandas as pd
from experiment import projected,admitted,features,matched_mask
from geometry import group_state
from analyze_extension import paired_ci,score

class Fixtures(unittest.TestCase):
 def test_role_rotation_preserves_q_and_sets_gain(self):
  rng=np.random.default_rng(7)
  for _ in range(25):
   q=rng.normal(size=32);m=rng.normal(size=32);p=projected(q,m);v=p/np.linalg.norm(p)
   w=projected(q,rng.normal(size=32));w-=w@v*v;w/=np.linalg.norm(w)
   for cosine in [0.,.5,1.]:
    direction=cosine*v+np.sqrt(1-cosine*cosine)*w
    self.assertAlmostEqual(np.linalg.norm(direction),1.,places=12);self.assertAlmostEqual(q@direction,0.,places=12);self.assertAlmostEqual(m@direction,cosine*np.linalg.norm(p),places=11)
 def test_candidate_bound_excludes_no_observed_joint_success(self):
  rng=np.random.default_rng(19)
  for _ in range(2000):
   h=np.arange(20)<rng.integers(1,20);z=rng.normal(size=20)*5;edit=z+rng.normal(size=20)*2;s=group_state(z,h);t=group_state(edit,h)
   if s['head_choice']!=t['head_choice'] and abs(1/(1+np.exp(-s['q']))-1/(1+np.exp(-t['q'])))<=.01:self.assertTrue(admitted(s,h))
 def test_checkpoint_partial_corrupt_and_identity(self):
  with tempfile.TemporaryDirectory() as folder:
   self.assertIsNone(restore(folder,'x','identity'))
   checkpoint(folder,'x','identity',{'result':1},{'delta':np.array([1.,2.])})
   self.assertEqual(restore(folder,'x','identity')['result'],1)
   with self.assertRaises(RuntimeError):restore(folder,'x','different')
   Path(folder,'x.data.json').write_text('{}')
   with self.assertRaises(RuntimeError):restore(folder,'x','identity')
 def test_reserved_cohort_and_prompt_identity(self):
  d=read_json(EXT/'protocol/design.json')
  for ds,cell in d['datasets'].items():
   c=set(cell['users']['calibration']);e=set(cell['users']['evaluation']);self.assertEqual(len(c),256);self.assertEqual(len(e),905 if ds=='ml1m' else 623);self.assertFalse(c&e)
   t=pd.read_parquet(Path(cell['prepared'])/'rows.parquet');self.assertTrue((t[t.typed_user.isin(c)].partition=='development').all());self.assertTrue((t[t.typed_user.isin(e)].partition=='test').all())
   self.assertEqual(len(cell['rows']['calibration']),768);self.assertEqual(len(cell['rows']['evaluation']),3*len(e))
 def test_structurally_unique_random_partition_is_ledger_case(self):
  z=np.arange(20,dtype=float);head=np.zeros(20,bool);head[-1]=True
  mask,reason=matched_mask(z,head,20240617,2556);self.assertIsNone(mask);self.assertTrue(reason['structurally_unavailable'])
  mask,reason=matched_mask(z,~head,20240617,2556);self.assertIsNone(mask);self.assertTrue(reason['structurally_unavailable'])
 def test_matching_reads_baseline_only_and_is_deterministic(self):
  z=np.linspace(-2,2,20);h=np.arange(20)%3==0
  a,ma=matched_mask(z,h,20240617,42);b,mb=matched_mask(z,h,20240617,42)
  self.assertTrue(np.array_equal(a,b));self.assertEqual(ma,mb);self.assertEqual(a.sum(),h.sum());self.assertEqual(group_state(z,a)['head_choice'],group_state(z,h)['head_choice'])
 def test_bootstrap_direction_and_degenerate_case(self):
  x=paired_ci(np.ones(12)*.1,draws=1000);self.assertGreater(x['ci'][0],0)
  y=paired_ci(-np.ones(12)*.1,draws=1000);self.assertLess(y['ci'][1],0)
  z=paired_ci(np.zeros(12),draws=1000);self.assertEqual(z['ci'],[0.,0.])
 def test_metric_rare_events(self):
  self.assertIsNone(score([0,0],[.1,.2],[1,1])['auc']);self.assertEqual(score([0,1],[0,1],[1,1])['brier'],0.)

if __name__=='__main__':
 suite=unittest.defaultTestLoader.loadTestsFromTestCase(Fixtures);result=unittest.TextTestRunner(verbosity=2).run(suite)
 write_json(EXT/'protocol/fixtures.json',{'status':'passed' if result.wasSuccessful() else 'failed','tests':result.testsRun,'sources':sources(),'checked_utc':now()})
 sys.exit(0 if result.wasSuccessful() else 1)
