"""Recompute v16 requested-direction rank table with the original user order."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from recompute import ROOT
DATA=ROOT/'data';OUT=ROOT/'results/recomputed';OUT.mkdir(exist_ok=True)
order=json.loads((DATA/'user_bootstrap_order.json').read_text())
names={'ml1m':'ML-1M','amazon_beauty':'Beauty','ml25m':'ML-25M','steam':'Steam'}
rng=np.random.default_rng(20261118)
rows=[]
for ds,label in names.items():
 exp='controllability_v2' if ds in ('ml1m','amazon_beauty') else 'external_validation_v3'
 for model in ('Qwen3-8B','Llama-3.1-8B-Instruct'):
  tag='Qwen' if model.startswith('Qwen') else 'Llama'
  df=pd.read_parquet(DATA/'derived'/f'{exp}__{ds}__{model}__held_predictions.parquet')
  assert df.row.is_unique and df.method.eq('joint').all() and np.allclose(df.budget,.05)
  df['rank_delta']=df.edit_positive_rank-df.base_positive_rank
  assert np.allclose(df.delta_ndcg10,df.edit_ndcg10-df.base_ndcg10)
  ordering=order[f'{exp}__{ds}']
  for head,name in ((1,'H to T'),(0,'T to H')):
   for subset,sub in (('All',df[df.initial_head==head]),('Joint',df[(df.initial_head==head)&(df.primary==1)])):
    u=sub.groupby('typed_user')[['rank_delta','delta_ndcg10']].mean()
    u=u.loc[sorted(u.index,key=ordering.__getitem__)]
    vals=u.to_numpy(float)
    draws=np.concatenate([vals[rng.integers(0,len(vals),(250,len(vals)))].mean(axis=1) for _ in range(40)])
    low,high=np.quantile(draws,[.025,.975],axis=0)
    point=vals.mean(axis=0)
    rows.append([label,tag,name,subset,len(sub),len(u),point[0],low[0],high[0],point[1],low[1],high[1]])
cols='dataset model direction subset prompts users rank rank_lo rank_hi ndcg ndcg_lo ndcg_hi'.split()
out=pd.DataFrame(rows,columns=cols)
out.to_csv(OUT/'directional_rank.csv',index=False)
ref=pd.read_csv(ROOT/'results/directional_rank.csv')
assert out[cols[:6]].equals(ref[cols[:6]])
assert np.allclose(out[cols[6:]],ref[cols[6:]],atol=1e-12),np.abs(out[cols[6:]]-ref[cols[6:]]).max()
print('PASS directional rank: 32 strata and all paired intervals')
