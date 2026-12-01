"""Synthetic finite controller check of the cost-reduced final evaluation profile."""
from pathlib import Path
import sys
import numpy as np
from scipy.special import softmax,logsumexp
sys.path.insert(0,str(Path(__file__).resolve().parent/'code'))
from experiment import context
from geometry import group_state,readout_gradients
from lib import read_json,EXT

class SyntheticEngine:
 def __init__(self):
  self.h=np.array([50.,40.]);self.hn=np.linalg.norm(self.h);self.head=np.arange(20)<4;self.W=np.random.default_rng(42).normal(size=(20,2));self.baseline=np.linspace(-.2,.2,20);self.suffix_calls=self.native_calls=self.backward_calls=0
 def evaluate(self,request,budget,gradient):
  actual=np.asarray(request,float);assert np.linalg.norm(actual)<=budget*self.hn+1e-6
  z=self.baseline+self.W@actual;s=group_state(z,self.head);gq,gm=readout_gradients(z,self.head,self.W);self.suffix_calls+=1
  return {'request':actual,'actual':actual,'z':z,'state':s,'gq':gq if gradient else None,'gm':gm if gradient else None,'label_mass':1.,'full_head_mass':float(softmax(z)[self.head].sum()),'top_is_label':True,'top_label_head':bool(self.head[np.argmax(z)]),'log_normalizer':float(logsumexp(z)),'shrinks':0}
 def audit(self,result):self.native_calls+=1
 def audit_gradients(self,zero):self.native_calls+=1

meta=type('Meta',(),{'positive_position':3,'mainstream':1.})()
engine=SyntheticEngine();payload,_=context(engine,meta,np.linspace(0,1,20),engine.head,read_json(EXT/'protocol/design.json'),'primary',False,False,{'projected_dose':.005,'penalty_method':'penalty_10'})
assert {v['method'] for v in payload['outcomes']}=={'projected_oneshot','joint','iter_projected','penalty_10','margin_feedback'}
assert len(payload['outcomes'])==5
assert next(v for v in payload['outcomes'] if v['method']=='projected_oneshot')['dose']==.005
assert all(v['updates']<=10 for v in payload['outcomes'])
print('PASS: final primary profile executes exactly the five frozen comparisons with calibrated dose/penalty and bounded updates; synthetic only.')
