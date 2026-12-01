"""Expanded calibration and once-frozen final test cohorts; metadata only."""
from lib import *
import pandas as pd

def main():
 target=EXT/'protocol/design.json'
 if target.exists():log('Expanded design already exists; preserving identity.');return
 previous=read_json(EXT.parent/'controllability_v1/protocol/design.json');datasets={};bound={}
 for ds in ['ml1m','amazon_beauty']:
  prep=prepared(ds,'Qwen3-4B');t=pd.read_parquet(prep/'rows.parquet');old=previous['datasets'][ds]
  dev=list(t.loc[t.partition=='development','typed_user'].unique());existing=old['users']['calibration']
  remainder=sorted(set(dev)-set(existing),key=lambda u:hashlib.sha256(('conditions-expanded-calibration-v2:'+u).encode()).hexdigest())
  calibration=existing+remainder[:192]
  evaluation=sorted(t.loc[t.partition=='test','typed_user'].unique(),key=lambda u:hashlib.sha256(('conditions-final-test-v2:'+u).encode()).hexdigest())
  assert len(calibration)==256 and not set(calibration)&set(evaluation)
  sets={'calibration':calibration,'evaluation':evaluation,'smoke':old['users']['smoke']}
  datasets[ds]={'prepared':str(prep),'users':sets,'rows':{k:t.loc[t.typed_user.isin(v),'row'].tolist() for k,v in sets.items()},'partition_map':{'calibration':'development','evaluation':'test','smoke':'development'},'historical_development_reuse':True}
  for p in [prep/'rows.parquet',prep/'metadata.npz',data_dir(ds)/'prompts.jsonl']:bound[str(p)]=sha(p)
 d={k:v for k,v in previous.items() if k not in ['datasets','input_hashes','created_utc','original_development_budget_amendment','historical_test_opened']}
 d.update(version='conditions_extension_v2_expanded',created_utc=now(),datasets=datasets,input_hashes=bound,calibration_users=256,full_test_evaluation=True,test_initially_locked=True,test_access_requires_frozen_calibration=True,full_grid_evaluation_users=128,direction_probe_users=64,evaluation_direction_probe_users=128,random_group_users=128,transfer_evaluation_users=96,main_evaluation_profile='all users: joint, iter_projected, calibrated penalty, calibrated one-shot, margin feedback at budget0.05; full diagnostic grid only first128 users',matching_revision='conditional random masks fix the initial winner group; structurally unique partitions are ledger exclusions for random controls only',predecessor_release_sha256=sha(EXT.parent/'controllability_v1/protocol/release.json'),protocol_amendment='v1 sample size inadequate for small effects; expanded before any final evaluation; random-group construction edge corrected',power_planning_sha256=sha(EXT/'protocol/power_planning.json'))
 write_json(target,d);log('Prepared calibration256 per dataset; final original test cohorts remain locked until calibration release.')

if __name__=='__main__':main()
