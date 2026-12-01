"""Check selected supplementary numeric tables against released record recomputations."""
from pathlib import Path
import re,json
import pandas as pd
import numpy as np
from sklearn.metrics import roc_auc_score,average_precision_score
from recompute import ROOT
text=(ROOT/'manuscript/supplementary.tex').read_text()
blocks=re.findall(r'\\begin\{longtable\}.*?\\end\{longtable\}',text,re.S)
assert len(blocks)==22,len(blocks)
R=ROOT/'results/recomputed'
checks=[]
def rows(i):
 out=[]
 for line in blocks[i-1].splitlines():
  if '&' in line and line.strip().endswith(r'\\'):
   f=[s.strip() for s in line.strip()[:-2].split('&')]
   if f[0] in ('ML-1M','Beauty','ML-25M','Steam') or f[0].startswith(('ML-1M /','Beauty /','ML-25M /','Steam /','Qwen','Llama')):
    out.append(f)
 return out
def eq(label,a,b):
 if a!=b:raise AssertionError(f'{label}: {a!r} != {b!r}')
 checks.append(label)
def f(x,n=2):return f'{float(x):.{n}f}'
def near(label,display,value):
 display=display.strip()
 value=float(value);shown=float(display.replace(r'\%','').replace(',',''))
 digits=len(display.split('.')[-1].replace(r'\%','')) if '.' in display else 0
 if abs(shown-value)>0.5*10**(-digits)+1e-9:raise AssertionError(f'{label}: {shown} != {value}')
 checks.append(label)
def interval(label,display,point,lo,hi,scale=1):
 nums=re.findall(r'[+-]?\d+(?:\.\d+)?',display)
 assert len(nums)==3,(label,display)
 for name,a,b in zip(['point','low','high'],nums,[point,lo,hi]):near(label+' '+name,a,scale*b)
ds={'ML-1M':'ml1m','Beauty':'amazon_beauty','ML-25M':'ml25m','Steam':'steam'}
flow=pd.read_csv(R/'dataset_flow.csv').set_index('dataset')
for row in rows(1):
 d=row[0];x=flow.loc[d]
 vals=[x.source_events,x.source_users,x.training_events,x.catalog_items,x.calibration_users,x.selected_users,x.defined_users]
 for i,v in enumerate(vals,1):eq(f'S1 {d} {i}',row[i],f'{int(v):,}')
 eq(f'S1 {d} head',row[8],f(x.candidate_head_percent))
mech={(x['dataset'],x['model']):x for x in json.loads((R/'mechanism.json').read_text())}
def cell(row):return mech[(ds[row[0]],row[1])]
for row in rows(2):
 x=cell(row);s=x['rates'];d=row[0];m=row[1]
 eq(f'S2 {d} {m} users',row[2],str(x['users']))
 eq(f'S2 {d} {m} contexts',row[3],str(x['contexts']))
 for i,key in enumerate(['primary','strict','initial_tie','final_tie','no_tie_primary','strict_gate'],4):
  eq(f'S2 {d} {m} {key}',row[i],f(100*s[key]))
for row in rows(3):
 x=cell(row);fail=x['failures'];d=row[0];m=row[1]
 for i,key in enumerate(['success','output_gate','transient_success','stall_or_zero_steps','probability_only','flip_only','neither'],2):
  eq(f'S3 {d} {m} {key}',row[i],f(100*fail.get(key,0)))
for row in rows(4):
 x=cell(row);d=row[0];m=row[1];dose=float(row[2]);rot=next(t for t in x['rotation'] if abs(t['dose']-dose)<1e-10)
 c=rot['comparisons']['null_half' if row[4]=='Half aligned' else 'null_orth']
 eq(f'S4 {d} {m} {dose} users',row[3],str(rot['users']))
 eq(f'S4 {d} {m} {dose} {row[4]} effect',row[5],f'{100*c["difference"]:.2f} [{100*c["ci"][0]:.2f}, {100*c["ci"][1]:.2f}]')
 eq(f'S4 {d} {m} {dose} {row[4]} n',row[6],str(c['similar_norm_prompts']))
 eq(f'S4 {d} {m} {dose} {row[4]} sensitivity',row[7],f(100*c['similar_norm_difference']))
direction={'margin\\_oneshot':'margin_oneshot','Half aligned':'null_half','Orthogonal':'null_orth','One-shot projection':'projected_oneshot','random':'random'}
for row in rows(5):
 x=cell(row);d=row[0];m=row[1]
 rot=next(t for t in x['rotation'] if abs(t['dose']-.05)<1e-10)
 v=rot['means'][direction[row[2]]]['executed']
 for i,key in enumerate(['norm','probability_drift','linear_progress','writeback','propagation','switch','progress'],3):
  eq(f'S5 {d} {m} {row[2]} {key}',row[i],f(v[key],4))
for row in rows(6):
 x=cell(row);s=x['rates'];d=row[0];m=row[1]
 for i,key in [(2,'base_history_logpop_error'),(3,'edit_history_logpop_error'),(4,'delta_history_logpop_error')]:eq(f'S6 {d} {m} {key}',row[i],f(s[key],4))
v4=pd.read_csv(ROOT/'source/archived_analysis/interface_scale_v4/summary.csv')
scale=pd.read_csv(ROOT/'source/archived_analysis/interface_scale_v4/paired_joint_contrasts.csv')
v5=pd.read_csv(ROOT/'source/archived_analysis/conditions_generation_v5/summary.csv')
transfer=pd.read_csv(ROOT/'source/archived_analysis/conditions_generation_v5/metrics.csv')
k10ci=pd.read_csv(ROOT/'source/archived_analysis/conditions_generation_v5/k10_brier_contrasts.csv')
for row in rows(8):
 d,m=[s.strip() for s in row[0].split('/')];dataset=ds[d];model=model_map[m] if 'model_map' in globals() else ('Qwen3-8B' if m=='Qwen' else 'Llama-3.1-8B-Instruct')
 def entry(arm):return v4[(v4.dataset==dataset)&(v4.model==model)&(v4.variant==arm)&(v4.method=='joint')].iloc[0]
 a,b=entry('k20_prefill'),entry('k10_prefill');c=scale[(scale.dataset==dataset)&(scale.model==model)&(scale.arm=='k10_prefill')].iloc[0]
 near(f'S8 {d} {m} K20',row[1],100*a.joint_rate);near(f'S8 {d} {m} K10',row[2],100*b.joint_rate)
 interval(f'S8 {d} {m} contrast',row[3],c.point,c.ci_lower,c.ci_upper,100)
 pair=row[4].split('/');near(f'S8 {d} {m} admitted K20',pair[0],100*a.structurally_admitted_rate);near(f'S8 {d} {m} admitted K10',pair[1],100*b.structurally_admitted_rate)
 near(f'S8 {d} {m} NDCG',row[5],b.mean_delta_ndcg10)
for row in rows(9):
 d,m=[s.strip() for s in row[0].split('/')];dataset=ds[d];model='Qwen3-8B' if m=='Qwen' else 'Llama-3.1-8B-Instruct'
 def entry(arm):return v5[(v5.dataset==dataset)&(v5.model==model)&(v5.arm==arm)].iloc[0]
 a,b=entry('k20_generation'),entry('k10_generation')
 for i,x,key in [(1,a,'v4_primary_rate'),(2,a,'choice_full_joint_rate'),(3,b,'v4_primary_rate'),(4,b,'choice_full_joint_rate')]:near(f'S9 {d} {m} {i}',row[i],100*x[key])
 pair=row[5].split('/');near(f'S9 {d} {m} valid K20',pair[0],100*a.choice_valid_pair_rate);near(f'S9 {d} {m} valid K10',pair[1],100*b.choice_valid_pair_rate)
for row in rows(10):
 d,m=[s.strip() for s in row[0].split('/')];dataset=ds[d];model='Qwen3-8B' if m=='Qwen' else 'Llama-3.1-8B-Instruct'
 x=transfer[(transfer.dataset==dataset)&(transfer.model==model)&(transfer.arm=='k10_prefill')].iloc[0]
 c=k10ci[(k10ci.dataset==dataset)&(k10ci.model==model)].iloc[0]
 near(f'S10 {d} {m} strict',row[1],100*x.strict_prevalence)
 near(f'S10 {d} {m} BASE',row[2],x.base_brier)
 near(f'S10 {d} {m} AUG',row[3],x.aug_brier)
 interval(f'S10 {d} {m} gain',row[4],c.point,c.ci_lower,c.ci_upper)
 assert c.draws==20000 and c.family_size==8
prediction=pd.concat([pd.read_csv(ROOT/'source/archived_analysis'/name/'prediction_metrics.csv') for name in ['controllability_v2','external_validation_v3']],ignore_index=True)
for no in [7,12,14]:
 for row in rows(no):
  if no==7:
   d,m=row[:2]
   for i,predictor,key in [(2,'base','brier'),(3,'aug','brier'),(4,'base','auc'),(5,'aug','auc')]:
    x=prediction[(prediction.dataset==ds[d])&(prediction.model==m)&(prediction.predictor==predictor)&(prediction.region=='strict_gate')].iloc[0]
    near(f'S7 {d} {m} {predictor} {key}',row[i],x[key])
  else:
   d,m=[s.strip() for s in row[0].split('/')];model='Qwen3-8B' if m=='Qwen' else 'Llama-3.1-8B-Instruct'
   x=prediction[(prediction.dataset==ds[d])&(prediction.model==model)&(prediction.predictor==row[2].lower())&(prediction.region==row[1])].iloc[0]
   for i,key in [(3,'brier'),(4,'auc'),(5,'average_precision')]:near(f'S{no} {d} {m} {row[2]} {key}',row[i],x[key])
answer_ci=pd.read_csv(ROOT/'source/archived_analysis/conditions_generation_v5/paired_scale_contrasts.csv')
for row in rows(15):
 d,m=[s.strip() for s in row[0].split('/')];model='Qwen3-8B' if m=='Qwen' else 'Llama-3.1-8B-Instruct'
 x=answer_ci[(answer_ci.dataset==ds[d])&(answer_ci.model==model)].iloc[0]
 near(f'S15 {d} {m} point',row[1],100*x.point)
 interval(f'S15 {d} {m} interval',f'0 {row[2]}',0,x.ci_lower,x.ci_upper,100)
 eq(f'S15 {d} {m} users',row[3],str(int(x.users)))
assert answer_ci.draws.eq(20000).all()
answer=pd.read_parquet(ROOT/'data/derived/audited_answers.parquet')
order=json.loads((ROOT/'data/user_bootstrap_order.json').read_text())
for row in rows(16):
 d,m=[s.strip() for s in row[0].split('/')];dataset=ds[d];model='Qwen3-8B' if m=='Qwen' else 'Llama-3.1-8B-Instruct';arm=row[1].replace('\\_','_')
 sub=answer[(answer.dataset==dataset)&(answer.model==model)&(answer.arm==arm)]
 user=sub.groupby('typed_user').choice_full_joint.mean()
 user=user.loc[sorted(user.index,key=order['conditions_generation_v5__'+dataset].__getitem__)]
 values=user.to_numpy(float);assert len(values)==128
 rng=np.random.default_rng(20261107)
 draws=np.concatenate([values[rng.integers(0,128,size=(500,128))].mean(axis=1) for _ in range(40)])
 lo,hi=np.quantile(draws,[.025,.975])
 near(f'S16 {d} {m} {arm} point',row[2],100*values.mean())
 interval(f'S16 {d} {m} {arm} CI',f'0 {row[3]}',0,lo,hi,100)
policy_metrics=pd.concat([pd.read_csv(ROOT/'source/archived_analysis'/name/'policy_metrics.csv') for name in ['controllability_v2','external_validation_v3']],ignore_index=True)
choices={}
for name in ['controllability_v2','external_validation_v3']:
 for x in json.loads((ROOT/'source/archived_analysis'/name/'summary.json').read_text())['cells']:
  choices[(x['dataset'],x['model'])]=x['choices']
for no in [17,18]:
 for row in rows(no):
  d,m=[s.strip() for s in row[0].split('/')];dataset=ds[d];model='Qwen3-8B' if m=='Qwen' else 'Llama-3.1-8B-Instruct'
  label=row[1]
  if label=='joint':method,budget='joint',.05
  elif label=='Iter. projection':method,budget='iter_projected',.05
  elif label.startswith('Penalty '):method,budget='penalty_'+re.search(r'\((\d+)\)',label).group(1),.05
  elif label=='One-shot projection':method,budget='projected_oneshot',choices[(dataset,model)]['projected_dose']
  elif label=='Margin feedback':method,budget='margin_feedback',.05
  else:raise AssertionError(label)
  x=policy_metrics[(policy_metrics.dataset==dataset)&(policy_metrics.model==model)&(policy_metrics.method==method)&(np.isclose(policy_metrics.budget,budget))]
  x=x[x.n_users==x.n_users.max()]
  assert len(x)==1,(no,d,m,label,len(x))
  x=x.iloc[0]
  for i,key,scale in [(2,'primary',100),(3,'strict',100),(4,'group_flip',100),(5,'delta_ndcg10',1),(6,'delta_hit1',1),(7,'delta_recall10',1),(8,'relative_actual_norm',1),(9,'suffix_calls',1)]:
   near(f'S{no} {d} {m} {label} {key}',row[i],scale*x[key])
independent=pd.read_parquet(ROOT/'data/derived/independent_validation_predictions.parquet')
for row in rows(19):
 model=row[0];policy=row[1];full='Qwen3-8B' if model=='Qwen' else 'Llama-3.1-8B-Instruct'
 sub=independent[independent.model==full]
 def mean(key):return sub.groupby('user')[key].mean().mean()
 for i,key,scale in [(2,policy+'_primary',100),(3,policy+'_strict',100),(4,policy+'_ndcg10',1),(5,policy+'_hit1',1),(6,policy+'_recall10',1),(7,policy+'_actual_norm',1),(8,policy+'_suffix_calls',1),(9,policy+'_backward_calls',1),(10,policy+'_seconds',1)]:
  near(f'S19 {model} {policy} {key}',row[i],scale*mean(key))
for row in rows(20):
 model,region,predictor=row[:3];full='Qwen3-8B' if model=='Qwen' else 'Llama-3.1-8B-Instruct'
 sub=independent[independent.model==full]
 if region=='condition':sub=sub[sub.strict_admitted]
 y=sub.joint_strict.astype(int);p=sub[predictor.lower()]
 weights=1/sub.groupby('user').user.transform('size')
 metrics={'brier':np.average((p-y)**2,weights=weights),'auc':roc_auc_score(y,p,sample_weight=weights),
          'ap':average_precision_score(y,p,sample_weight=weights),'observed':np.average(y,weights=weights),
          'forecast':np.average(p,weights=weights)}
 for i,key in [(3,'brier'),(4,'auc'),(5,'ap'),(6,'observed'),(7,'forecast')]:near(f'S20 {model} {region} {predictor} {key}',row[i],metrics[key])
directional=pd.read_csv(ROOT/'results/recomputed/directional_rank.csv')
for row in rows(21):
 d,m,direction,subset=row[:4]
 x=directional[(directional.dataset==d)&(directional.model==m)&(directional.direction==direction)&(directional.subset==subset)].iloc[0]
 eq(f'S21 {d} {m} {direction} {subset} prompts',row[4],str(int(x.prompts)))
 eq(f'S21 {d} {m} {direction} {subset} users',row[5],str(int(x.users)))
 interval(f'S21 {d} {m} {direction} {subset} rank',row[6],x['rank'],x.rank_lo,x.rank_hi)
 interval(f'S21 {d} {m} {direction} {subset} NDCG',row[7],x.ndcg,x.ndcg_lo,x.ndcg_hi)
contrasts=pd.read_csv(R/'contrasts.csv').set_index(['dataset','model','contrast'])
labels={'BASE - AUG Brier':'base_minus_augmented_brier','source\\_BASE - AUG Brier':'source_base_minus_augmented_brier','Joint - one-shot':'joint_vs_calibrated_one_shot','Joint - iterative projection':'joint_vs_iter_projected','Joint - penalty':'joint_vs_calibrated_penalty'}
model_map={'Qwen':'Qwen3-8B','Llama':'Llama-3.1-8B-Instruct'}
for no in (11,13):
 for row in rows(no):
  d,m=[s.strip() for s in row[0].split('/')]
  x=contrasts.loc[(ds[d],model_map[m],labels[row[1]])]
  eq(f'S{no} {d} {m} {row[1]} effect',row[2],f(x.effect,5))
  eq(f'S{no} {d} {m} {row[1]} CI',row[3],f'[{x.ci_lower:.5f}, {x.ci_upper:.5f}]')
  eq(f'S{no} {d} {m} {row[1]} users',row[4],f'{int(x.users):,}')
cross=pd.read_csv(R/'crossed_contrasts.csv')
for row in rows(22):
 x=cross[(cross.model==row[0])&(cross.contrast==row[1])].iloc[0]
 eq(f'S22 {row[0]} {row[1]} effect',row[2],f(x.effect))
 eq(f'S22 {row[0]} {row[1]} CI',row[3],f'[{x.lo:.2f}, {x.hi:.2f}]')
audited_tables=sorted({int(re.match(r'S(\d+)\b',name).group(1)) for name in checks})
assert audited_tables==list(range(1,23)),audited_tables
report={'status':'PASS','displayed_numeric_checks':len(checks),'tables_checked':[f'S{i}' for i in audited_tables],'checks':checks}
(R/'supplement_audit.json').write_text(json.dumps(report,indent=2)+'\n')
print('PASS',len(checks),'supplementary values across',len(audited_tables),'tables')
