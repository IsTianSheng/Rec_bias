"""Keep bootstrap user ordering while excluding original identifiers."""
from pathlib import Path
import hashlib,json
import pandas as pd
ROOT=Path(__file__).resolve().parents[2]
DEST=Path(__file__).resolve().parents[1]
def pseudo(dataset,value):return 'u_'+hashlib.sha256((str(dataset)+':'+str(value)).encode()).hexdigest()[:16]
result={}
for exp in ['controllability_v2','external_validation_v3']:
 for file in sorted((ROOT/'extensions'/exp/'outputs').glob('*__held_predictions.parquet')):
  dataset=file.name.split('__')[0]
  originals=sorted(pd.read_parquet(file,columns=['typed_user']).typed_user.unique())
  key=exp+'__'+dataset
  mapping={pseudo(dataset,v):i for i,v in enumerate(originals)}
  if key in result:assert mapping==result[key]
  result[key]=mapping
file=ROOT/'extensions/independent_k20_v7/validation_predictions.parquet'
originals=sorted(pd.read_parquet(file,columns=['user']).user.unique())
result['independent_k20_v7__ml25m']={pseudo('ml25m',v):i for i,v in enumerate(originals)}
file=ROOT/'extensions/conditions_generation_v5/outputs/analysis/audited_answers.parquet'
answers=pd.read_parquet(file,columns=['dataset','typed_user'])
for dataset,group in answers.groupby('dataset'):
 originals=sorted(group.typed_user.unique())
 result['conditions_generation_v5__'+dataset]={pseudo(dataset,v):i for i,v in enumerate(originals)}
(DEST/'data/user_bootstrap_order.json').write_text(json.dumps(result,indent=2)+'\n')
print({k:len(v) for k,v in result.items()})
