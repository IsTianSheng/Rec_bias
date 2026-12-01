"""Check displayed v16 main-table cells and the three plotted numeric series.

This deliberately fails on a mismatched displayed value. It is a claim-level audit,
not a substitute for reading the manuscript's prose and supplementary material.
"""
from pathlib import Path
import re,json
import pandas as pd
from recompute import ROOT
R=ROOT/'results/recomputed'
main=(ROOT/'manuscript/main.tex').read_text()
source=ROOT/'source/manuscript_research/figure_inputs'
checks=[]
def table(label):
 blocks=re.findall(r'\\begin\{table\*?\}.*?\\end\{table\*?\}',main,re.S)
 found=[b for b in blocks if r'\label{'+label+'}' in b]
 assert len(found)==1,label
 rows=[]
 for line in found[0].splitlines():
  if '&' in line and line.strip().endswith(r'\\'):
   rows.append([x.strip() for x in line.strip()[:-2].split('&')])
 return rows[1:]
def match(name,got,expected):
 if str(got)!=str(expected):raise AssertionError(f'{name}: manuscript={got!r}, recomputed={expected!r}')
 checks.append(name)
def fmt(x,n):return f'{x:.{n}f}'
flows=pd.read_csv(R/'dataset_flow.csv').set_index('dataset')
for row in table('tab:data'):
 ds=row[0];r=flows.loc[ds]
 for col,val in [(1,r.training_events),(2,r.catalog_items),(3,r.calibration_users)]:match(f'data {ds} {col}',row[col].replace(',',''),str(int(val)))
 match(f'data {ds} cohort',row[4],f'{int(r.selected_users):,} / {int(r.defined_users):,}')
 match(f'data {ds} head',row[5],fmt(r.candidate_head_percent,2))
ind=pd.read_csv(R/'independent.csv').set_index('model')
for row in table('tab:independentpolicy'):
 model=row[0];r=ind.loc[model]
 match(f'independent policy {model} joint',row[1],fmt(r.joint_success_percent,2)+r'\%')
 match(f'independent policy {model} band',row[2],fmt(r.band_success_percent,2)+r'\%')
 match(f'independent policy {model} contrast',row[3],f'{r.band_minus_joint_pp:.2f} [{r.band_lo_pp:.2f}, {r.band_hi_pp:.2f}]')
contrasts=pd.read_csv(R/'contrasts.csv')
base_aug=contrasts[contrasts.contrast.eq('base_minus_augmented_brier')].set_index(['dataset','model'])
pred=[]
for name in ['controllability_v2','external_validation_v3']:
 p=pd.read_csv(ROOT/'source/archived_analysis'/name/'prediction_metrics.csv')
 pred.append(p)
pred=pd.concat(pred,ignore_index=True)
# Brier point estimates are independently reconstructed by recompute.py.
recomputed_brier=pd.read_csv(R/'prediction_brier.csv') if (R/'prediction_brier.csv').exists() else None
for row in table('tab:prediction'):
 ds,model=[s.strip() for s in row[0].split('/')]
 d={'ML-1M':'ml1m','Beauty':'amazon_beauty','ML-25M':'ml25m','Steam':'steam'}[ds]
 m={'Qwen':'Qwen3-8B','Llama':'Llama-3.1-8B-Instruct'}[model]
 r=base_aug.loc[(d,m)]
 match(f'prediction {ds} {model} gain',row[3],f'{r.effect:.5f} [{r.ci_lower:.5f}, {r.ci_upper:.5f}]')
 if recomputed_brier is not None:
  b=recomputed_brier.set_index(['dataset','model']).loc[(d,m)]
  match(f'prediction {ds} {model} BASE',row[1],fmt(b.base_brier,5))
  match(f'prediction {ds} {model} AUG',row[2],fmt(b.aug_brier,5))
for row in table('tab:independent'):
 r=ind.loc[row[0]]
 for col,val in [(1,r.base_brier),(2,r.aug_brier)]:match(f'independent Brier {row[0]} {col}',row[col],fmt(val,5))
 match(f'independent Brier {row[0]} gain',row[3],f'{r.brier_gain:.5f} [{r.brier_lo:.5f}, {r.brier_hi:.5f}]')
cross=pd.read_csv(R/'crossed_rates.csv').set_index(['model','arm'])
for row in table('tab:crossed'):
 r=cross.loc[(row[0],row[1])]
 for col,val in [(2,r.joint_rate),(3,r.projection_rate)]:match(f'cross {row[0]} {row[1]} {col}',row[col],fmt(val,2))
 match(f'cross {row[0]} {row[1]} gain',row[4],f'{r.gain:.2f} [{r.lo:.2f}, {r.hi:.2f}]')
overlap=pd.read_csv(R/'answer_overlap.csv').set_index(['dataset','model'])
for row in table('tab:answer_overlap'):
 r=overlap.loc[(row[0],row[1])]
 for col,key in enumerate(['both','score_only','answer_only','neither','invalid','single_group'],start=2):
  match(f'answer overlap {row[0]} {row[1]} {key}',row[col],str(int(r[key])))
# Verify inputs actually plotted by the original v16 plotting code. Its table
# source is retained verbatim under source/manuscript_research/figure_inputs.
policy=pd.read_csv(R/'policy.csv').set_index(['dataset','model','policy'])
rel=pd.read_csv(R/'relevance.csv').set_index(['dataset','model','policy'])
ans=pd.read_csv(R/'answers.csv').set_index(['dataset','model'])
for filename in ['policy','control_relevance','answers']:
 lines=(source/f'{filename}.tex').read_text().splitlines()
 rows=[]
 for line in lines:
  if line.startswith(('ML-1M /','Beauty /','ML-25M /','Steam /')):
   rows.append([x.strip().replace(r'\%','') for x in line.rsplit(r'\\',1)[0].split('&')])
 assert len(rows)==8,(filename,len(rows))
 for row in rows:
  ds,model=[x.strip() for x in row[0].split('/')]
  if filename=='policy':
   for col,key in [(2,'joint'),(3,'iter_projected'),(4,'penalty'),(5,'one_shot')]:
    v=policy.loc[(ds,model,key),'success_percent'];match(f'figure policy {ds} {model} {key}',row[col],fmt(v,2))
  elif filename=='control_relevance':
   for col,key in [(2,'joint'),(3,'iter_projected')]:
    v=rel.loc[(ds,model,key),'delta_ndcg10'];match(f'figure relevance {ds} {model} {key}',row[col],fmt(v,4))
  else:
   v=ans.loc[(ds,model)];
   for col,key in [(1,'score_joint_percent'),(2,'answer_joint_percent')]:match(f'figure answer {ds} {model} {key}',row[col],fmt(v[key],2))
report={'manuscript':'v16','status':'PASS','numeric_display_checks':len(checks),'scope':'six main numeric tables and the exact numeric inputs to policy/relevance/answer figures; direction figure checked separately against mechanism source','checks':checks}
(ROOT/'results/recomputed/manuscript_audit.json').write_text(json.dumps(report,indent=2)+'\n')
print('PASS',len(checks),'displayed main-table and figure-input values')
