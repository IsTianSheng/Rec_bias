"""Collect compact official analysis outputs and remove direct user/row identifiers."""
from pathlib import Path
import hashlib,json,shutil
import pandas as pd
ROOT=Path(__file__).resolve().parents[2]
DEST=Path(__file__).resolve().parents[1]
items=[]
def sha(b):return hashlib.sha256(b).hexdigest()
def pseudo(kind,dataset,value):return kind+'_'+sha((str(dataset)+':'+str(value)).encode())[:16]
def take(path,alias=None):
 src=ROOT/path
 df=pd.read_parquet(src)
 if 'dataset' in df.columns:dataset=df['dataset'].astype(str)
 else:dataset=pd.Series(['ml25m']*len(df),index=df.index)
 for col in ['typed_user','user']:
  if col in df.columns:df[col]=[pseudo('u',d,v) for d,v in zip(dataset,df[col])]
 for col in ['row','id']:
  if col in df.columns:
   if col=='id':df=df.drop(columns=['id'])
   else:df[col]=[pseudo('c',d,v) for d,v in zip(dataset,df[col])]
 dest=DEST/'data/derived'/((alias or src.name))
 dest.parent.mkdir(parents=True,exist_ok=True)
 df.to_parquet(dest,index=False,compression='zstd')
 items.append({'source':path,'source_sha256':sha(src.read_bytes()),'output':str(dest.relative_to(DEST)),
               'output_sha256':sha(dest.read_bytes()),'rows':len(df),'columns':list(df.columns),'bytes':dest.stat().st_size})
 print(dest.relative_to(DEST),len(df),dest.stat().st_size,flush=True)
for exp in ['controllability_v2','external_validation_v3']:
 for f in sorted((ROOT/'extensions'/exp/'outputs').glob('*__held_predictions.parquet')):
  take(str(f.relative_to(ROOT)),exp+'__'+f.name)
take('extensions/independent_k20_v7/validation_predictions.parquet','independent_validation_predictions.parquet')
take('extensions/interface_scale_v4/outputs/analysis/all_outcomes.parquet','interface_all_outcomes.parquet')
take('extensions/conditions_generation_v5/outputs/analysis/audited_answers.parquet','audited_answers.parquet')
take('extensions/conditions_generation_v5/outputs/prediction_transfer/context_predictions.parquet','transfer_predictions.parquet')
for name in ['crossed_endpoints.csv','answer_overlap.csv','directional_rank.csv','crossed_rates.csv','crossed_contrasts.csv','crossed_analysis.json']:
 src=ROOT/'manuscript/ipm_revision_v16/research'/name
 out=DEST/'results'/name
 shutil.copy2(src,out)
 items.append({'source':str(src.relative_to(ROOT)),'source_sha256':sha(src.read_bytes()),'output':str(out.relative_to(DEST)),'output_sha256':sha(out.read_bytes()),'bytes':out.stat().st_size})
(DEST/'provenance/derived_exports.json').write_text(json.dumps(items,indent=2)+'\n')
