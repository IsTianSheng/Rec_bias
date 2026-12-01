"""Recompute the dataset flow from frozen protocol and preprocessing manifests."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[2]
DEST=Path(__file__).resolve().parents[1]
NAMES={'ml1m':'ML-1M','amazon_beauty':'Beauty','ml25m':'ML-25M','steam':'Steam'}
rows=[]
for exp in ['controllability_v2','external_validation_v3']:
 design=json.loads((ROOT/'extensions'/exp/'protocol/design.json').read_text())
 summary=json.loads((ROOT/'extensions'/exp/'outputs/analysis/summary.json').read_text())
 for ds,entry in design['datasets'].items():
  prepared=Path(entry['prepared'])
  if exp=='controllability_v2':
   flow=json.loads((ROOT.parent/'current/inputs/revision_v3/data/trainonly_v3'/ds/'attrition.json').read_text())
   raw_events,raw_users=flow['n_raw_events'],flow['n_users_raw']
   core=flow['core_iterations'][-1]
   train_events,catalog=core['events_remaining'],core['items_remaining']
  else:
   flow=json.loads((prepared/'dataset_manifest.json').read_text())
   lineage=flow['lineage'];raw_events=lineage.get('raw_events',lineage.get('retained_events'))
   raw_users=lineage.get('raw_users',lineage.get('retained_users'))
   core=flow['flow']['train_only_iterations'][-1]
   train_events,catalog=core['events'],core['items']
  meta=pd.read_parquet(prepared/'rows.parquet')
  selected=meta[meta.typed_user.isin(entry['users']['evaluation'])]
  with np.load(prepared/'metadata.npz') as z:share=z['head'][selected.row.to_numpy()].mean()
  defined=next(c['eligible_users'] for c in summary['cells'] if c['dataset']==ds)
  rows.append({'dataset':NAMES[ds],'source_events':raw_events,'source_users':raw_users,
               'training_events':train_events,'catalog_items':catalog,'calibration_users':len(entry['users']['calibration']),
               'selected_users':len(entry['users']['evaluation']),'defined_users':defined,'candidate_head_percent':100*share})
  print(ds,len(selected),share,flush=True)
pd.DataFrame(rows).to_csv(DEST/'results/recomputed/dataset_flow.csv',index=False)
