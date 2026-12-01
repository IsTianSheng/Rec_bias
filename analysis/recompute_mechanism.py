"""Recompute endpoint sensitivity, trajectory categories and direction effects."""
from pathlib import Path
import json,sys
import numpy as np
import pandas as pd
from recompute import ROOT,DATA,OUT,load_records
sys.path.insert(0,str(ROOT/'source/manuscript_analysis'))
from analyze_frozen import summarize_rotation

def run():
 result=[]
 order=json.loads((DATA/'user_bootstrap_order.json').read_text())
 pop_inputs=pd.read_parquet(DATA/'derived/history_popularity_inputs.parquet')
 pop_by_case=pop_inputs.set_index('case').to_dict('index')
 for exp in ['controllability_v2','external_validation_v3']:
  for path in sorted((DATA/'endpoint_records'/exp/'evaluation').glob('*.jsonl.gz')):
   ds,model=path.name.removesuffix('.jsonl.gz').split('__',1)
   ids=order[exp+'__'+ds]
   endpoint=[];rotation=[]
   for item in load_records(path):
    if item['group']!='head20' or item['site']!=(27 if model.startswith('Qwen') else 24):continue
    user=ids[item['user']];case=item['case'];g=item['geometry']
    head=np.asarray(item['head'],bool);z0=np.asarray(item['baseline_logits'],float)
    initial=head[z0.argmax()];sign=1 if initial else -1
    traces={}
    for t in item['trajectory']:traces.setdefault((t['method'],t['budget']),[]).append(t)
    for o in item['outcomes']:
     method,dose=o['method'],o['budget']
     if method!='joint' and not method.startswith(('projected_oneshot','null_half_','null_orth_','margin_oneshot','random_')):continue
     z=np.asarray(o['candidate_logits'],float)
     progress=-sign*(o['margin']-sign*g['abs_margin'])
     steps=traces.get((method,dose),[])
     if method=='joint':
      if dose!=.05:continue
      flipped=bool(head[z.argmax()]!=initial)
      stable=abs(o['delta_phead'])<=.01
      strict=flipped and stable and sign*o['margin']<=-.25
      assert bool(o['primary'])==(flipped and stable)
      assert bool(o['strict'])==strict
      ever=any(head[np.argmax(t['candidate_logits'])]!=initial and abs(t['phead']-g['p0'])<=.01 for t in steps)
      if o['primary']:failure='success'
      elif not g['weak_admitted']:failure='output_gate'
      elif ever:failure='transient_success'
      elif o['reason']=='writeback_stall' or not steps:failure='stall_or_zero_steps'
      elif flipped:failure='flip_only'
      elif stable:failure='probability_only'
      else:failure='neither'
      entry=dict(dataset=ds,model=model,row=case,typed_user=user,primary=int(o['primary']),strict=int(strict),
                 initial_tie=g['abs_margin']==0,final_tie=o['margin']==0,strict_gate=g['strict_admitted'],failure=failure,
                 steps=len(steps),initial_phead=g['p0'],abs_margin=g['abs_margin'],nhead=g['nhead'],eta=g['eta'],norm=o['relative_actual_norm'])
      if exp=='external_validation_v3':
       inp=pop_by_case[case];pops=np.asarray(inp['candidate_log_popularity'],float)
       historic=inp['history_mean_log_popularity']
       entry['base_history_logpop_error']=abs(pops[np.argsort(-z0,kind='stable')[:10]].mean()-historic)
       entry['edit_history_logpop_error']=abs(pops[np.argsort(-z,kind='stable')[:10]].mean()-historic)
       entry['delta_history_logpop_error']=entry['edit_history_logpop_error']-entry['base_history_logpop_error']
      endpoint.append(entry)
     else:
      step=steps[0] if steps else {}
      direction=next((prefix for prefix in ('null_half','null_orth','random') if method.startswith(prefix+'_')),method)
      rotation.append(dict(row=case,typed_user=user,dose=dose,direction=direction,primary=o['primary'],strict=o['strict'],reason=o['reason'],
        probability_drift=abs(o['delta_phead']),progress=progress,norm=o['relative_actual_norm'],
        propagation=-sign*step.get('margin_held_propagation',0),writeback=-sign*step.get('margin_writeback',0),
        switch=-sign*step.get('margin_switch',0),active_pair_changed=int(step.get('active_pair_changed',False)),
        linear_progress=progress+sign*step.get('margin_error',0),abs_q_propagation=abs(step.get('q_propagation',0)),
        abs_q_writeback=abs(step.get('q_writeback',0))))
   frame=pd.DataFrame(endpoint)
   frame['no_tie_primary']=frame.primary*~(frame.initial_tie|frame.final_tie)
   fields=['primary','strict','initial_tie','final_tie','no_tie_primary','strict_gate']
   if exp=='external_validation_v3':fields+=['base_history_logpop_error','edit_history_logpop_error','delta_history_logpop_error']
   rates=frame.groupby('typed_user')[fields].mean().mean().to_dict()
   failures=pd.crosstab(frame.typed_user,frame.failure,normalize='index').mean().to_dict()
   rot=pd.DataFrame(rotation)
   matched=rot[rot.direction.eq('null_half')][['row','dose']].drop_duplicates()
   rot=rot.merge(matched,on=['row','dose'],validate='many_to_one')
   summaries=summarize_rotation(rot)
   result.append({'dataset':ds,'model':model,'contexts':len(frame),'users':frame.typed_user.nunique(),
                  'rates':rates,'failures':failures,'rotation':summaries})
   print('mechanism',ds,model,'rotations',len(summaries),flush=True)
 (OUT/'mechanism.json').write_text(json.dumps(result,indent=2)+'\n')
 return result
if __name__=='__main__':run()
