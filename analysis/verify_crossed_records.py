"""Verify crossed endpoint CSV against complete released source records."""
from pathlib import Path
import gzip,json
import numpy as np
import pandas as pd
from recompute import ROOT
source=ROOT/'data/crossed_records.jsonl.gz'
rows=[]
with gzip.open(source,'rt',encoding='utf-8') as stream:
 for line in stream:
  record=json.loads(line)
  original=record['arms']['original']
  for arm,item in record['arms'].items():
   d={'user':record['user'],'model':record['model'],'arm':arm,'defined':item['defined']}
   if item['defined']:
    initial=item['initial'];d['initial_group']=initial['group'];d['initial_p_head']=initial['p_head']
    d['initial_success']=initial['success']
    for policy in ('joint','projection'):
     out=item[policy]
     assert out['success']==(out['group']!=initial['group'] and abs(out['p_head']-initial['p_head'])<=.01)
     d[policy+'_group']=out['group'];d[policy+'_p_head']=out['p_head'];d[policy+'_success']=out['success']
    d['initial_item_changed']=initial['item']!=original['initial']['item']
    d['initial_group_changed']=initial['group']!=original['initial']['group']
   else:
    d['joint_success']=False
    d['projection_success']=False
   rows.append(d)
actual=pd.DataFrame(rows).sort_values(['user','model','arm']).reset_index(drop=True)
ref=pd.read_csv(ROOT/'results/crossed_endpoints.csv').sort_values(['user','model','arm']).reset_index(drop=True)
assert len(actual)==len(ref)==1024
for column in ref:
 a,b=actual[column],ref[column]
 if pd.api.types.is_numeric_dtype(b) and not pd.api.types.is_bool_dtype(b):
  assert np.allclose(a.astype(float),b.astype(float),equal_nan=True,atol=1e-12),(column,(a-b).abs().max())
 else:assert a.fillna('NA').astype(str).equals(b.fillna('NA').astype(str)),column
print('PASS 256 source records, 1,024 crossed endpoints and all success flags')
