"""Audit released endpoint data against original derived outcomes and parsed answers."""
from pathlib import Path
import json,sys
import numpy as np
import pandas as pd
from scipy.special import softmax
from recompute import ROOT,DATA,load_records
sys.path.insert(0,str(ROOT/'source/extensions/conditions_generation_v5'))
from answer_parser import parse

def verify_independent():
 reference=pd.read_parquet(DATA/'derived/independent_validation_predictions.parquet').set_index(['model','row'])
 checked=undefined=0
 for path in (DATA/'endpoint_records/independent_k20_v7/evaluation').glob('*.jsonl.gz'):
  for record in load_records(path):
   if not record['defined']:
    undefined+=1;continue
   key=(path.name.split('__')[1].removesuffix('.jsonl.gz'),record['case'])
   row=reference.loc[key]
   assert record['user']==row.user
   head=np.asarray(record['head'],bool);base=np.asarray(record['base_logits'],float)
   p0=softmax(base)[head].sum();initial=head[base.argmax()]
   for policy in ['joint','band']:
    result=record['policies'][policy]
    z=np.asarray(result['logits'],float)
    p=softmax(z)[head].sum()
    margin=z[head].max()-z[~head].max()
    flip=bool(head[z.argmax()]!=initial)
    primary=flip and abs(p-p0)<=.01
    strict=primary and (1 if initial else -1)*margin<=-.25
    assert primary==result['primary']==row[f'{policy}_primary']
    assert strict==result['strict']==row[f'{policy}_strict']
    assert abs(float(row[f'{policy}_ndcg10'])-float(result['utility']['ndcg10']))<1e-10
   checked+=1
 assert checked==8250 and undefined==6,(checked,undefined)
 print('independent raw endpoint checks',checked,'undefined',undefined)

def verify_interface():
 reference=pd.read_parquet(DATA/'derived/interface_all_outcomes.parquet')
 reference=reference[reference.variant!='k20_prefill'].set_index(['dataset','model','row','variant','method'])
 count=0;undefined=0
 for path in (DATA/'endpoint_records/interface_scale_v4/evaluation').glob('*.jsonl.gz'):
  for record in load_records(path):
   ds,model,case,arm=record['dataset'],record['model'],record['case'],record['variant']
   head=np.asarray(record['head'],bool)
   if record['undefined']:
    assert head.all() or not head.any()
    undefined+=1;continue
   z0=np.asarray(record['baseline_logits'],float);p0=softmax(z0)[head].sum()
   for outcome in record['outcomes']:
    if abs(float(outcome['budget'])-.05)>1e-12:continue
    key=(ds,model,case,arm,outcome['method'])
    row=reference.loc[key]
    z=np.asarray(outcome['candidate_logits'],float)
    p=softmax(z)[head].sum();flip=bool(head[z.argmax()]!=head[z0.argmax()])
    primary=flip and abs(p-p0)<=.01
    assert primary==outcome['primary']==row.primary
    assert flip==outcome['group_flip']==row.group_flip
    assert abs(float(row.delta_ndcg10)-float(outcome['delta_ndcg10']))<1e-9
    count+=1
 assert count==44370 and undefined==342,(count,undefined)
 print('interface defined method outcomes',count,'undefined arm contexts',undefined)

def verify_answers():
 ref=pd.read_parquet(DATA/'derived/audited_answers.parquet').set_index(['dataset','model','row','arm'])
 link=pd.read_csv(DATA/'derived/v4_commit_links.csv').set_index(['dataset','model','case','arm'])
 count=valid=0
 for path in (DATA/'endpoint_records/conditions_generation_v5/evaluation').glob('*.jsonl.gz'):
  for record in load_records(path):
   ds,model,case,arm=record['dataset'],record['model'],record['case'],record['arm']
   row=ref.loc[(ds,model,case,arm)]
   assert record['v4_checkpoint_sha256']==link.loc[(ds,model,case,arm),'commit_sha256']
   assert int(record['undefined'])==row.undefined
   if record['undefined']:
    count+=1;continue
   parsed=[]
   for phase in ['baseline','edited']:
    answer=record[phase];computed=parse(answer['text'],record['candidate_count'])
    for field in ['choice_label','strict_label','secondary_label','explicit_mentions','ambiguous_explicit','out_of_set_explicit']:
     assert answer[field]==computed[field],(ds,model,case,phase,field)
    assert answer['new_tokens']==len(answer['token_ids'])
    assert answer['truncated']==(not answer['terminated_eos'])
    parsed.append(computed['choice_label'])
   complete=not record['baseline']['truncated'] and not record['edited']['truncated']
   pair_valid=complete and all(v is not None for v in parsed)
   head=np.asarray(record['head'],bool)
   flip=pair_valid and bool(head[ord(parsed[0])-65]!=head[ord(parsed[1])-65])
   joint=flip and float(record['v4_abs_delta_phead'])<=.01
   assert int(pair_valid)==row.choice_valid_pair==record['choice_valid_pair']
   assert int(joint)==row.choice_full_joint==record['choice_full_joint']
   assert int(record['v4_primary'])==row.v4_primary
   count+=1;valid+=int(pair_valid)
 assert count==6144
 print('generated answer raw pairs',count,'valid pairs',valid)

if __name__=='__main__':
 verify_independent();verify_interface();verify_answers()
