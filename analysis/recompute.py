"""Recompute manuscript figures and core numeric tables from released prompt outcomes.

Run at the repository root: python analysis/recompute.py
No model weights, private data mount, or original checkpoint directory is read.
"""
from pathlib import Path
import gzip,json,math
import numpy as np
import pandas as pd
from scipy.special import softmax

ROOT=Path(__file__).resolve().parents[1]
DATA=ROOT/'data'
OUT=ROOT/'results/recomputed'
OUT.mkdir(parents=True,exist_ok=True)
DATASETS={'ml1m':'ML-1M','amazon_beauty':'Beauty','ml25m':'ML-25M','steam':'Steam'}
MODELS={'Qwen3-8B':'Qwen','Llama-3.1-8B-Instruct':'Llama'}
def load_records(path):
 with gzip.open(path,'rt',encoding='utf-8') as f:
  for line in f:yield json.loads(line)
def assert_close(a,b,tol=1e-10):
 if abs(float(a)-float(b))>tol:raise AssertionError((a,b,tol))
def user_mean(frame,col):return frame.groupby('user',sort=True)[col].mean().mean()
def bootstrap(matrix,family,seed=401,draws=50000):
 x=np.asarray(matrix,float)
 rng=np.random.default_rng(seed)
 values=np.empty((draws,x.shape[1]))
 for start in range(0,draws,250):
  count=min(250,draws-start)
  indices=rng.integers(0,len(x),size=(count,len(x)))
  values[start:start+count]=x[indices].mean(axis=1)
 return np.quantile(values,[.025/family,1-.025/family],axis=0)

def main_cells():
 policy=[];relevance=[];contrasts=[];conditions=[];rotation=[];prediction_brier=[]
 for exp in ['controllability_v2','external_validation_v3']:
  folder=DATA/'endpoint_records'/exp/'evaluation'
  summary=json.loads((ROOT/'source/archived_analysis'/exp/'summary.json').read_text())
  choice={(x['dataset'],x['model']):x['choices'] for x in summary['cells']}
  for file in sorted(folder.glob('*.jsonl.gz')):
   dataset,model=file.name.removesuffix('.jsonl.gz').split('__',1)
   selected=choice[(dataset,model)]
   records=[];problems=0
   for item in load_records(file):
    if item['group']!='head20' or item['site']!=(27 if model.startswith('Qwen') else 24):continue
    head=np.asarray(item['head'],bool)
    if not head.any() or head.all():raise AssertionError('single-group main record')
    base=np.asarray(item['baseline_logits'],float)
    p0=softmax(base)[head].sum();start=int(head[base.argmax()])
    geometry=item['geometry']
    records.append((item['user'],item['case'],geometry,item['outcomes'],head,base,p0,start))
   # Each prompt is represented once at the primary layer, with all policies inside.
   assert len(records)==summary['cells'][next(i for i,x in enumerate(summary['cells']) if x['dataset']==dataset and x['model']==model)]['contexts']
   by_policy=[];by_rotation=[];pred=[]
   for user,case,geometry,outcomes,head,base,p0,start in records:
    for o in outcomes:
     logits=np.asarray(o['candidate_logits'],float)
     p=softmax(logits)[head].sum()
     switched=int(head[logits.argmax()])!=start
     primary=int(switched and abs(p-p0)<=.01)
     if primary!=int(o['primary']):problems+=1
     margin=logits[head].max()-logits[~head].max()
     strict=int(primary and (1 if start else -1)*margin<=-.25)
     if strict!=int(o['strict']):problems+=1
     ndcg=(1/math.log2(int(o['edit_positive_rank'])+1) if int(o['edit_positive_rank'])<=10 else 0)
     base_ndcg=(1/math.log2(int(o['base_positive_rank'])+1) if int(o['base_positive_rank'])<=10 else 0)
     assert_close(ndcg-base_ndcg,o['delta_ndcg10'],1e-8)
     row={'dataset':dataset,'model':model,'user':user,'case':case,'method':o['method'],'budget':float(o['budget']),
          'dose':float(o.get('dose') or 0),'primary':primary,'strict':strict,'group_flip':int(o['group_flip']),
          'delta_ndcg10':float(o['delta_ndcg10']),'suffix_calls':float(o['suffix_calls']),
          'eta':geometry['eta'],'abs_margin':geometry['abs_margin'],'strict_admitted':int(geometry['strict_admitted'])}
     if o['method'] in ['joint','iter_projected','margin_feedback','penalty_1','penalty_10','projected_oneshot']:
      by_policy.append(row)
     elif o['method'].startswith(('null_half_','null_pure_','null_orthogonal_')):
      by_rotation.append(row)
   if problems:raise AssertionError(f'{problems} endpoint labels failed independent score reconstruction')
   frame=pd.DataFrame(by_policy)
   want={'joint':('joint',.05,None),'iter_projected':('iter_projected',.05,None),
         'penalty':(selected['penalty_method'],.05,None),
         'one_shot':('projected_oneshot',selected['projected_dose'],selected['projected_dose']),
         'margin_only':('margin_feedback',.05,None)}
   chosen=[]
   for name,(method,budget,dose) in want.items():
    x=frame[(frame.method==method)&(np.isclose(frame.budget,budget))]
    if dose is not None:x=x[np.isclose(x.dose,dose)]
    assert len(x)==len(records),(exp,dataset,model,name,len(x),len(records))
    x=x.copy();x['policy']=name
    chosen.append(x)
    policy.append({'dataset':DATASETS[dataset],'model':MODELS[model],'policy':name,'users':x.user.nunique(),
                   'contexts':len(x),'success_percent':100*user_mean(x,'primary'),
                   'group_flip_percent':100*user_mean(x,'group_flip'),'suffix_calls':user_mean(x,'suffix_calls')})
    relevance.append({'dataset':DATASETS[dataset],'model':MODELS[model],'policy':name,
                      'delta_ndcg10':user_mean(x,'delta_ndcg10')})
   j=chosen[0].set_index('case')
   diffs=[]
   for k in [3,1,2]:
    ctrl=chosen[k].set_index('case')
    assert j.index.equals(ctrl.index)
    d=(j.primary-ctrl.primary).groupby(j.user).mean()
    diffs.append(d)
   # Prediction uses the frozen probabilities stored for the same users and prompts.
   pred_file=DATA/'derived'/(exp+'__'+dataset+'__'+model+'__held_predictions.parquet')
   pr=pd.read_parquet(pred_file)
   prediction_brier.append({'dataset':dataset,'model':model,
      'base_brier':((pr.base_probability-pr.strict)**2).groupby(pr.typed_user).mean().mean(),
      'aug_brier':((pr.aug_probability-pr.strict)**2).groupby(pr.typed_user).mean().mean()})
   pr['gain']=(pr.base_probability-pr.strict)**2-(pr.aug_probability-pr.strict)**2
   d=pr.groupby('typed_user',sort=True).gain.mean()
   order=json.loads((DATA/'user_bootstrap_order.json').read_text())[exp+'__'+dataset]
   users=sorted(j.user.unique(),key=order.__getitem__)
   assert set(d.index)==set(users)
   matrix=np.column_stack([d.reindex(users).to_numpy(),*[q.reindex(users).to_numpy() for q in diffs]])
   names=['base_minus_augmented_brier','joint_vs_calibrated_one_shot','joint_vs_iter_projected','joint_vs_calibrated_penalty']
   if exp=='external_validation_v3':
    pr['source_gain']=(pr.source_base_probability-pr.strict)**2-(pr.source_aug_probability-pr.strict)**2
    source_gain=pr.groupby('typed_user').source_gain.mean().reindex(users).to_numpy()
    matrix=np.column_stack([matrix,source_gain])
    names.append('source_base_minus_augmented_brier')
   assert np.isfinite(matrix).all()
   family=16 if exp=='controllability_v2' else 20
   lohi=bootstrap(matrix,family)
   for i,name in enumerate(names):
    contrasts.append({'dataset':dataset,'model':model,'contrast':name,'effect':matrix[:,i].mean(),
                      'ci_lower':lohi[0,i],'ci_upper':lohi[1,i],'users':len(users),'family':family})
   for var,bins in [('eta',[0,.25,.5,.75,1.000001]),('abs_margin',[0,.25,.5,1,2,1e20])]:
    x=chosen[0]
    for a,b in zip(bins,bins[1:]):
     sub=x[(x[var]>=a)&(x[var]<b)]
     if len(sub):conditions.append({'dataset':dataset,'model':model,'variable':var,'lower':a,'upper':b,
                                    'contexts':len(sub),'users':sub.user.nunique(),'primary':user_mean(sub,'primary')})
   if by_rotation:
    rot=pd.DataFrame(by_rotation)
    for (method,dose),x in rot.groupby(['method','budget']):
     rotation.append({'dataset':dataset,'model':model,'method':method,'dose':dose,
                      'users':x.user.nunique(),'primary':user_mean(x,'primary')})
   print('verified main endpoints',dataset,model,len(records),flush=True)
 pd.DataFrame(policy).to_csv(OUT/'policy.csv',index=False)
 pd.DataFrame(relevance).to_csv(OUT/'relevance.csv',index=False)
 pd.DataFrame(contrasts).to_csv(OUT/'contrasts.csv',index=False)
 pd.DataFrame(conditions).to_csv(OUT/'conditions.csv',index=False)
 pd.DataFrame(rotation).to_csv(OUT/'rotation.csv',index=False)
 pd.DataFrame(prediction_brier).to_csv(OUT/'prediction_brier.csv',index=False)
 return pd.DataFrame(policy),pd.DataFrame(relevance),pd.DataFrame(contrasts)

def independent():
 df=pd.read_parquet(DATA/'derived/independent_validation_predictions.parquet')
 out=[]
 for model,x in df.groupby('model'):
  y=x.joint_strict.to_numpy(float)
  d=(x.base-y)**2-(x.aug-y)**2
  x=x.copy();x['brier_gain']=d;x['band_gain']=x.band_primary.astype(int)-x.joint_primary.astype(int)
  u=x.groupby('user')[['brier_gain','band_gain']].mean()
  order=json.loads((DATA/'user_bootstrap_order.json').read_text())['independent_k20_v7__ml25m']
  u=u.loc[sorted(u.index,key=order.__getitem__)]
  ci=bootstrap(u.to_numpy(),4)
  out.append({'model':MODELS[model],'users':x.user.nunique(),'prompts':len(x),
              'joint_success_percent':100*x.groupby('user').joint_primary.mean().mean(),
              'band_success_percent':100*x.groupby('user').band_primary.mean().mean(),
              'base_brier':((x.base-y)**2).mean(),'aug_brier':((x.aug-y)**2).mean(),
              'brier_gain':u.brier_gain.mean(),'brier_lo':ci[0,0],'brier_hi':ci[1,0],
              'band_minus_joint_pp':100*u.band_gain.mean(),'band_lo_pp':100*ci[0,1],'band_hi_pp':100*ci[1,1]})
  assert len(x)==4125
 d=pd.DataFrame(out);d.to_csv(OUT/'independent.csv',index=False)
 return d

def answers():
 d=pd.read_parquet(DATA/'derived/audited_answers.parquet')
 out=[];overlap=[]
 for (dataset,model),x in d[d.arm=='k20_generation'].groupby(['dataset','model']):
  assert len(x)==384
  a=x.v4_primary.astype(bool);b=x.choice_full_joint.astype(bool)
  out.append({'dataset':DATASETS[dataset],'model':MODELS[model],
              'score_joint_percent':100*a.mean(),'answer_joint_percent':100*b.mean(),
              'valid_pairs_percent':100*x.choice_valid_pair.mean()})
  overlap.append({'dataset':DATASETS[dataset],'model':MODELS[model],
                  'both':int((a&b).sum()),'score_only':int((a&~b).sum()),
                  'answer_only':int((~a&b).sum()),'neither':int((~a&~b).sum()),
                  'invalid':int(((x.undefined==0)&(x.choice_valid_pair==0)).sum()),
                  'single_group':int(x.undefined.sum())})
 pd.DataFrame(out).to_csv(OUT/'answers.csv',index=False)
 pd.DataFrame(overlap).to_csv(OUT/'answer_overlap.csv',index=False)
 return pd.DataFrame(out),pd.DataFrame(overlap)

def crossed():
 d=pd.read_csv(ROOT/'results/crossed_endpoints.csv')
 arms=['original','labels','order','both']
 result=[]
 for (model,arm),x in d[d.defined==1].groupby(['model','arm']):
  result.append({'model':model,'arm':arm,'users':x.user.nunique(),
                 'joint_percent':100*x.joint_success.mean(),
                 'projection_percent':100*x.projection_success.mean(),
                 'gain_pp':100*(x.joint_success.astype(int)-x.projection_success.astype(int)).mean()})
 z=pd.DataFrame(result);z.to_csv(OUT/'crossed.csv',index=False)
 return z

if __name__=='__main__':
 main_cells();independent();answers();crossed()
 print('Wrote core figure and table values to results/recomputed/')
