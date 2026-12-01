"""Synthetic end-to-end calibration/evaluation check, never scientific evidence."""
from pathlib import Path
import sys,tempfile,json
import numpy as np,pandas as pd,joblib
sys.path.insert(0,str(Path(__file__).resolve().parent/'code'))
import analyze_extension as a
from lib import write_json,sha

def make_frames(split,ds,model):
 rows=[]
 for u in range(12):
  for permutation in range(3):
   row=3*u+permutation;signal=u/12;eta=.15+.8*((u+permutation)%5)/4
   common={'dataset':ds,'model':model,'split':split,'row':row,'id':str(row),'typed_user':str(u),'site':24,'group':'head20','p0':.3+.2*signal,'abs_margin':signal,'nhead':4,'log_margin_cost':-5+3*signal,'initial_head':int(u%2),'eta':eta,'neg_log_eta':-np.log(eta),'margin_cost':.002+.05*signal,'role_cost':(.002+.05*signal)/eta,'strict_admitted':u!=11,'candidate_logits':[float(i) for i in range(20)],'baseline_candidate_logits':[0.]*20,'head':[True]*4+[False]*16,'group_flip':int(u%2==0),'delta_ndcg10':-.01,'delta_hit1':-.01,'delta_recall10':-.01,'delta_history_calibration':.02,'relative_actual_norm':.02,'suffix_calls':3,'native_audit_calls':1,'primary_eps_0.005':int(u%3==0),'primary_eps_0.01':int(u%3==0),'primary_eps_0.02':int(u%3==0)}
   for method in ['joint','iter_projected','penalty_1','penalty_10','projected_oneshot']:
    budgets=[.005,.02,.05] if method=='projected_oneshot' else [.02,.05]
    for budget in budgets:
     success=int(u<10 and (u+permutation)%3==0 and (method=='joint' or u<6))
     rows.append(dict(common,method=method,budget=budget,dose=budget if method=='projected_oneshot' else None,primary=success,strict=success))
   rows.append(dict(common,group='matched_20240617',method='joint',budget=.05,dose=None,primary=0,strict=0,matching_phead_gap=.01,matching_abs_margin_gap=.1,within_calipers=True))
 return pd.DataFrame(rows),pd.DataFrame()

with tempfile.TemporaryDirectory() as tmp:
 a.EXT=Path(tmp)/'external_validation_v3';(a.EXT/'protocol').mkdir(parents=True);(a.EXT/'outputs').mkdir()
 source=a.EXT.parent/'controllability_v2';(source/'protocol').mkdir(parents=True);(source/'outputs/calibration_models').mkdir(parents=True)
 write_json(source/'protocol/release.json',{})
 models=['Qwen3-8B','Llama-3.1-8B-Instruct']
 for ds in ['ml1m','amazon_beauty']:
  for model in models:
   joblib.dump({'base_model':None,'base_constant':.1,'aug_model':None,'aug_constant':.2},source/'outputs/calibration_models'/(ds+'__'+model+'.joblib'))
 files={str(p.relative_to(source)):sha(p) for p in (source/'outputs/calibration_models').glob('*.joblib')}
 write_json(source/'protocol/calibration_release.json',{'extension_release_sha256':sha(source/'protocol/release.json'),'files':files})
 cells={ds:{'new_user_confirmation':ds=='ml25m','exploratory':ds=='steam','historical_selected_users':{'calibration':0,'evaluation':0}} for ds in ['ml25m','steam']}
 write_json(a.EXT/'protocol/design.json',{'datasets':cells,'models':models,'budgets':[.02,.05],'bootstrap_seeds':[401,402],'family_size':20,'external_source_map':{'ml25m':'ml1m','steam':'amazon_beauty'}})
 write_json(a.EXT/'protocol/release.json',{})
 a.verify_release=lambda:{};a.sources=lambda:{};a.frames=make_frames
 a.calibrate();a.analyze()
 comparisons=json.loads((a.EXT/'outputs/analysis/confirmatory_contrasts.json').read_text())
 assert len(comparisons)==20
 assert sum(c['contrast']=='source_base_minus_augmented_brier' for c in comparisons)==4
 for c in comparisons:assert set(c['seeds'])=={'401','402'}
 assert (a.EXT/'outputs/analysis/condition_strata.csv').exists()
 print('PASS synthetic calibration + frozen source transfer + held analysis, all 20 contrasts and 40 intervals; no scientific data used.')
