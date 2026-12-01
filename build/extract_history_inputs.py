"""Extract only numeric inputs used for the manuscript's log-popularity error."""
from pathlib import Path
import hashlib,json,sys
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[2]
DEST=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'manuscript/anti_defensive_v7'))
from analyze_frozen import history
rows=[];sources={}
def sha(path):
 h=hashlib.sha256()
 with open(path,'rb') as f:
  for block in iter(lambda:f.read(1<<20),b''):h.update(block)
 return h.hexdigest()
def pseudo(kind,ds,value):return kind+'_'+hashlib.sha256((ds+':'+str(value)).encode()).hexdigest()[:16]
for ds in ['ml25m','steam']:
 folder=ROOT/'extensions/external_validation_v3/data'/ds
 meta=pd.read_parquet(folder/'rows.parquet');hist=history(folder,meta.user_id.unique())
 with np.load(folder/'metadata.npz') as z:pops=z['pop']
 for row in meta.itertuples(index=False):
  if row.cohort_split!='evaluation':continue
  rows.append({'dataset':ds,'case':pseudo('c',ds,row.row),'user':pseudo('u',ds,row.typed_user),
               'candidate_log_popularity':pops[row.row].tolist(),
               'history_mean_log_popularity':float(hist.loc[row.user_id,'log_popularity'])})
 sources[ds]={p.name:sha(p) for p in [folder/'rows.parquet',folder/'metadata.npz',folder/'train.parquet',folder/'popularity_train.parquet']}
 out=DEST/'data/derived/history_popularity_inputs.parquet'
 out.parent.mkdir(parents=True,exist_ok=True)
 pd.DataFrame(rows).to_parquet(out,index=False,compression='zstd')
 print(ds,'rows',len([r for r in rows if r['dataset']==ds]),flush=True)
(DEST/'provenance/history_input_sources.json').write_text(json.dumps(sources,indent=2)+'\n')
