"""Recompute v4 candidate and v5 answer/K10 predictor paired intervals."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from recompute import ROOT
D=ROOT/'data/derived';A=ROOT/'source/archived_analysis';O=ROOT/'results/recomputed';O.mkdir(exist_ok=True)
order=json.loads((ROOT/'data/user_bootstrap_order.json').read_text())

def ordered(series,dataset):
 return series.loc[sorted(series.index,key=order['conditions_generation_v5__'+dataset].__getitem__)].to_numpy(float)
def ci(values,draws,chunk,seed,family):
 rng=np.random.default_rng(seed);v=np.empty(draws)
 for start in range(0,draws,chunk):
  count=min(chunk,draws-start)
  v[start:start+count]=values[rng.integers(0,len(values),size=(count,len(values)))].mean(axis=1)
 return np.quantile(v,[.025/family,1-.025/family])
checks=[];rows=[]
v4=pd.read_parquet(D/'interface_all_outcomes.parquet')
ref=pd.read_csv(A/'interface_scale_v4/paired_joint_contrasts.csv')
for ds in ['ml1m','amazon_beauty','ml25m','steam']:
 for model in ['Qwen3-8B','Llama-3.1-8B-Instruct']:
  cell=v4[(v4.dataset==ds)&(v4.model==model)&(v4.method=='joint')]
  pivot=cell.pivot(index='row',columns='variant',values='primary')
  users=cell[cell.variant=='k20_prefill'].set_index('row').typed_user
  for arm_index,arm in enumerate(('k10_prefill','k20_generation','k10_generation')):
   diff=(pivot[arm]-pivot['k20_prefill']).groupby(users).mean()
   vals=ordered(diff,ds);assert len(vals)==128
   lo,hi=ci(vals,10000,128,20240617+arm_index,6)
   x=ref[(ref.dataset==ds)&(ref.model==model)&(ref.arm==arm)].iloc[0]
   assert np.allclose([vals.mean(),lo,hi],[x.point,x.ci_lower,x.ci_upper],atol=1e-15),(ds,model,arm,[vals.mean(),lo,hi],[x.point,x.ci_lower,x.ci_upper])
   rows.append(dict(experiment='v4',dataset=ds,model=model,arm=arm,point=vals.mean(),low=lo,high=hi))
   checks.append(f'v4 {ds} {model} {arm}')
v5=pd.read_parquet(D/'audited_answers.parquet')
ref=pd.read_csv(A/'conditions_generation_v5/paired_scale_contrasts.csv')
for ds in ['ml1m','amazon_beauty','ml25m','steam']:
 for model in ['Qwen3-8B','Llama-3.1-8B-Instruct']:
  cell=v5[(v5.dataset==ds)&(v5.model==model)]
  pivot=cell.pivot(index='row',columns='arm',values='choice_full_joint')
  users=cell[cell.arm=='k20_generation'].set_index('row').typed_user
  diff=(pivot.k10_generation-pivot.k20_generation).groupby(users).mean()
  vals=ordered(diff,ds);assert len(vals)==128
  lo,hi=ci(vals,20000,500,20261106,8)
  x=ref[(ref.dataset==ds)&(ref.model==model)].iloc[0]
  assert np.allclose([vals.mean(),lo,hi],[x.point,x.ci_lower,x.ci_upper],atol=1e-15)
  rows.append(dict(experiment='v5_answers',dataset=ds,model=model,arm='k10_minus_k20',point=vals.mean(),low=lo,high=hi))
  checks.append(f'v5 answers {ds} {model}')
transfer=pd.read_parquet(D/'transfer_predictions.parquet')
ref=pd.read_csv(A/'conditions_generation_v5/k10_brier_contrasts.csv')
for ds in ['ml1m','amazon_beauty','ml25m','steam']:
 for model in ['Qwen3-8B','Llama-3.1-8B-Instruct']:
  part=transfer[(transfer.dataset==ds)&(transfer.model==model)&(transfer.arm=='k10_prefill')].copy()
  part['gain']=(part.base_probability-part.strict)**2-(part.aug_probability-part.strict)**2
  vals=ordered(part.groupby('typed_user').gain.mean(),ds);assert len(vals)==128
  lo,hi=ci(vals,20000,500,20261106,8)
  x=ref[(ref.dataset==ds)&(ref.model==model)].iloc[0]
  assert np.allclose([vals.mean(),lo,hi],[x.point,x.ci_lower,x.ci_upper],atol=1e-15),(ds,model,[vals.mean(),lo,hi],[x.point,x.ci_lower,x.ci_upper])
  rows.append(dict(experiment='v5_k10_predictor',dataset=ds,model=model,arm='base_minus_aug',point=vals.mean(),low=lo,high=hi))
  checks.append(f'v5 predictor {ds} {model}')
pd.DataFrame(rows).to_csv(O/'followup_intervals.csv',index=False)
(O/'followup_interval_audit.json').write_text(json.dumps({'status':'PASS','contrasts':len(checks),'checks':checks},indent=2)+'\n')
print('PASS',len(checks),'follow-up paired effects and intervals')
