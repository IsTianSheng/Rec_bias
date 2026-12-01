"""Fixed-budget development control; native gradients, no label-driven tuning."""
import argparse,fcntl,os,shutil,sys
from contextlib import contextmanager
from pathlib import Path
os.environ['HF_HUB_OFFLINE']='1';os.environ['TRANSFORMERS_OFFLINE']='1'
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
os.environ.setdefault('OMP_NUM_THREADS','4');os.environ.setdefault('OPENBLAS_NUM_THREADS','4')
sys.path[:0]=[str(Path(__file__).resolve().parents[1]/'code'),str(Path(__file__).resolve().parent)]
import numpy as np
import pandas as pd
from common import ROOT,Run,config,model_dir,prepared,read_json,require_fixtures,data_dir,cache_path,write_json,sha
from dataio import load_cell,select_rows,historical_pad_lengths,historical_padding_flags,repeated_envelope
from suffix_execution import capture_suffix_inputs,edited_suffix
from live import edit_hook,verify_site,output_tensor,replace_output
from geometry import effect_record,group_state
from controller_math import minimum_step,limit_update


@contextmanager
def current_gradient(module,request,store):
 import torch
 def hook(_m,_a,out):
  raw=output_tensor(out);original=raw[:,-1,:].detach().float()
  wanted=(original+torch.as_tensor(request,dtype=torch.float32,device=raw.device)).to(raw.dtype)
  leaf=wanted.float().detach().requires_grad_(True)
  store.update(original=original,leaf=leaf,actual_delta=wanted.float().detach()-original)
  modified=raw.clone();modified[:,-1,:]=leaf.to(raw.dtype)
  return replace_output(out,modified)
 handle=module.register_forward_hook(hook)
 try:yield
 finally:handle.remove()


def realize_request(h,request,budget,dtype,device):
 import torch
 h=torch.as_tensor(h,dtype=torch.float32,device=device)
 request=np.asarray(request,dtype=np.float32)
 for attempts in range(33):
  r=torch.as_tensor(request,device=device)
  actual=(h+r).to(dtype).float()-h
  if float(torch.linalg.vector_norm(actual))<=budget:
   return request,actual.cpu().numpy().astype(float),attempts
  request=request*.9
 return np.zeros_like(request),np.zeros_like(request,dtype=float),33


def main():
 import torch
 from transformers import AutoTokenizer,AutoModelForCausalLM
 ap=argparse.ArgumentParser();ap.add_argument('--dataset',required=True,choices=['ml1m','amazon_beauty'])
 ap.add_argument('--model',required=True,choices=['Qwen3-4B','Llama-3.2-3B'])
 ap.add_argument('--users',type=int,default=2);ap.add_argument('--smoke',action='store_true')
 ap.add_argument('--parent-role-run',required=True);args=ap.parse_args()
 require_fixtures()
 receipt=read_json(ROOT/'data/controller_fixtures_latest.json')
 if receipt['status']!='passed':raise RuntimeError('controller fixtures not passed')
 for filename,expected in receipt['inputs'].items():
  if sha(filename)!=expected:raise RuntimeError('controller source/plan/tests changed after fixtures')
 if not 1<=args.users<=16:raise ValueError('controller development budget 1..16 users')
 lock=(ROOT/'data/supervision/active.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 if not torch.cuda.is_available():raise RuntimeError('GPU required; no CPU substitution')
 device='cuda:0';torch.set_num_threads(4);torch.use_deterministic_algorithms(True);torch.backends.cuda.matmul.allow_tf32=False;torch.manual_seed(config()['master_seed']);torch.cuda.manual_seed_all(config()['master_seed'])
 if torch.cuda.mem_get_info()[0]<12*1024**3:raise RuntimeError('insufficient free GPU; do not displace other jobs')
 parent=Path(args.parent_role_run).resolve();rec=read_json(parent/'run_record.json')
 if rec['status']!='success' or rec['stage']!='role_live' or rec.get('partition')!='development' or rec['dataset']!=args.dataset or rec['model_tag']!=args.model:
  raise ValueError('completed matching role development parent required')
 stage='controller_smoke' if args.smoke else 'controller_development'
 with Run(stage,args.dataset,args.model) as run:
  for p in [Path(__file__),Path(__file__).with_name('controller_math.py'),ROOT/'docs/CONTROLLER_DEVELOPMENT_PLAN.md',parent/'run_record.json',parent/'per_prompt_effects.parquet',cache_path(args.dataset,args.model)]:run.input(p)
  for p in [Path(__file__),Path(__file__).with_name('controller_math.py')]:shutil.copyfile(p,run.path/p.name)
  run.record.update(partition='development',reportable=not args.smoke,development_revision=2);run.save()
  prep=prepared(args.dataset,args.model);run.input(prep/'directions.npz')
  cell=load_cell(args.dataset,args.model);tokenpath=data_dir(args.dataset)/'token_ids'/(args.model+'.parquet');run.input(tokenpath);tokens=pd.read_parquet(tokenpath)
  if tokens.id.tolist()!=cell['table'].id.tolist():raise ValueError('token/cache sequence mismatch')
  pads=historical_pad_lengths(tokens.n_tokens.to_numpy(),cell['meta']['batch_size'],cell['meta']['max_length'])
  flags=historical_padding_flags(tokens.n_tokens.to_numpy(),cell['meta']['batch_size'],cell['meta']['max_length'])
  md=model_dir(args.model);wm=read_json(md/'model.safetensors.index.json')['weight_map']
  for name in sorted(set(wm.values()))+['config.json','tokenizer.json','tokenizer_config.json']:run.input(md/name)
  tokenizer=AutoTokenizer.from_pretrained(str(md),local_files_only=True,trust_remote_code=False)
  if tokenizer.pad_token_id is None:tokenizer.pad_token=tokenizer.eos_token
  labelids=[tokenizer.encode(c,add_special_tokens=False) for c in 'ABCDEFGHIJKLMNOPQRST']
  if any(len(v)!=1 for v in labelids) or len(set(v[0] for v in labelids))!=20:raise ValueError('invalid label tokens')
  labelids=torch.tensor([v[0] for v in labelids],device=device)
  lm=AutoModelForCausalLM.from_pretrained(str(md),local_files_only=True,trust_remote_code=False,dtype=torch.bfloat16,attn_implementation='sdpa').to(device).eval();lm.requires_grad_(False)
  L=len(lm.model.layers);sites=[round(.75*L)] if args.smoke else sorted({round(L*f) for f in config()['layer_fractions']})
  budgets=[.02] if args.smoke else [.02,.05];B=16;active=B-1
  selected=select_rows(cell['table'],'development',min(args.users,2) if args.smoke else args.users)
  final=[];trajectory=[];exclusions=[];verified={};parts=run.path/'parts';parts.mkdir()
  for n,row in enumerate(selected):
   meta=cell['table'].iloc[row];head=cell['head'][row];pop=cell['pop'][row]
   if not(head.any() and (~head).any()):exclusions.append({'row':int(row),'reason':'single_group'});continue
   frozen=tokens.iloc[row].input_ids.tolist()
   fresh=tokenizer(cell['rows'][row]['prompt'],add_special_tokens=False)['input_ids']
   if fresh!=frozen:raise RuntimeError('tokenizer lineage mismatch')
   ids,mask=repeated_envelope(frozen,int(pads[row]),B,tokenizer.pad_token_id,flags[row])
   enc={'input_ids':torch.tensor(ids,device=device),'attention_mask':torch.tensor(mask,dtype=torch.long,device=device)}
   cache={}
   with torch.no_grad(),capture_suffix_inputs(lm,sites,cache):native=lm(**enc,use_cache=False,logits_to_keep=1).logits
   baseline=native[0,-1,labelids].float().cpu().numpy().astype(float);state=group_state(baseline,head);p0=float(1/(1+np.exp(-state['q'])))
   old=cell['logits'][row]
   if abs((baseline-baseline.mean())-(old-old.mean())).max()>.5:raise RuntimeError('cache logit fidelity failed')
   hmask=torch.tensor(head,device=device);sign=1. if state['head_choice'] else -1.;mtarget=-sign*.25
   for site in sites:
    if site not in verified:verified[site]=verify_site(lm,enc,site)[0]
    module=verified[site];h=cache['states'][site][0,-1,:].float().cpu().numpy().astype(float);hn=float(np.linalg.norm(h))
    oldh=np.asarray(cell['hidden'][row,site,:],float)
    if np.linalg.norm(h-oldh)/max(np.linalg.norm(oldh),1e-12)>.03:raise RuntimeError('cache hidden fidelity failed')
    pp=parent/'parts'/f'row{row}_site{site}.npz';run.input(pp)
    with np.load(pp) as saved:gq0,gm0=saved['gradient_q'],saved['gradient_margin']
    with torch.no_grad():
     noop=edited_suffix(lm,site,cache)
    if not torch.equal(noop,native):raise RuntimeError('suffix no-op full vocabulary parity failed')
    for budget in budgets:
     bound=budget*hn
     for method in ['unconstrained_margin','mass_constrained_margin']:
      constrained=method=='mass_constrained_margin';request=np.zeros_like(h,dtype=np.float32);reason='iteration_limit';queries=0;updates=0
      structurally_infeasible=constrained and ((sign>0 and p0-.01>head.sum()/(head.sum()+1)) or (sign<0 and p0+.01<1/((~head).sum()+1)))
      if structurally_infeasible:reason='global_mass_bound_abstention'
      for iteration in range(6):
       req,actual,shrinks=realize_request(h,request,bound,cache['states'][site].dtype,device);request=req
       rb=np.zeros((B,len(h)),np.float32);rb[:active]=request
       store={};need_gradient=iteration<5 and not structurally_infeasible
       if need_gradient:
        with torch.enable_grad(),current_gradient(module,rb,store):
         output=lm(**enc,use_cache=False,logits_to_keep=1).logits
         z=output[:,-1,:][:,labelids].float()
         current=z[0].detach().cpu().numpy().astype(float);cs=group_state(current,head)
         q=(torch.logsumexp(z[:active,hmask],1)-torch.logsumexp(z[:active,~hmask],1)).sum()
         m=(z[:active,cs['head_winner']]-z[:active,cs['tail_winner']]).sum()
         gq=torch.autograd.grad(q,store['leaf'],retain_graph=True)[0][0].detach().cpu().numpy().astype(float)
         gm=torch.autograd.grad(m,store['leaf'])[0][0].detach().cpu().numpy().astype(float)
        if not np.array_equal(store['actual_delta'][0].cpu().numpy().astype(float),actual):raise RuntimeError('precomputed/native writeback mismatch')
       else:
        with torch.no_grad():output=edited_suffix(lm,site,cache,rb,store=store)
        current=output[0,-1,labelids].float().cpu().numpy().astype(float);cs=group_state(current,head);gq=gm=None
       with torch.no_grad():
        replay=edited_suffix(lm,site,cache,rb)
       if not torch.equal(output.detach(),replay):raise RuntimeError('current-edit full vocabulary native/suffix parity failed')
       queries+=1;pcurrent=float(1/(1+np.exp(-cs['q'])));margin_done=sign*cs['margin']<=-.25
       accepted=margin_done and (not constrained or abs(pcurrent-p0)<=.01)
       rowrec={'row':int(row),'typed_user':meta.typed_user,'site':site,'budget':budget,'method':method,'iteration':iteration,
          'q':cs['q'],'margin':cs['margin'],'phead':pcurrent,'raw_logits':current.tolist(),
          'relative_actual_norm':float(np.linalg.norm(actual)/hn),'budget_shrink_attempts':shrinks,'target_margin':mtarget,
          'accepted':bool(accepted),'mass_error':abs(pcurrent-p0)}
       trajectory.append(rowrec)
       receipt={'requested_delta':request,'actual_delta':actual,'baseline_h':h,'head':head,'logits':current,'baseline_logits':baseline}
       if gq is not None:receipt.update(gradient_q=gq,gradient_margin=gm)
       np.savez(parts/f'row{row}_site{site}_b{budget}_{method}_i{iteration}.npz',**receipt)
       if structurally_infeasible:break
       if accepted:reason='target_reached';break
       if iteration==5:break
       step,info=minimum_step(gq,gm,state['q']-cs['q'],mtarget-cs['margin'],constrained)
       rowrec.update(info)
       if info['rank']<info['requested_rank']:reason='rank_deficient';break
       updated=limit_update(request,step,.005*hn,bound)
       _,next_actual,_=realize_request(h,updated,bound,cache['states'][site].dtype,device)
       if np.array_equal(next_actual,actual):reason='actual_writeback_stall';break
       request=updated;updates+=1
      event=effect_record(baseline,current,head,pop,int(meta.positive_position),float(meta.mainstream),gq0,gm0,actual)
      event.update({'row':int(row),'id':meta.id,'typed_user':meta.typed_user,'partition':'development','direction':method,'dose':budget,
         'site':f'block_out({site-1})','cache_idx':site,'raw_logits':baseline.tolist(),'edited_logits':current.tolist(),
         'relative_actual_norm':float(np.linalg.norm(actual)/hn),'updates':updates,'model_queries':queries,
         'stop_reason':reason,'mass_preserving_flip':int(event['group_flip'] and abs(event['delta_phead'])<=.01),
         'target_reached':bool(reason=='target_reached'),'structurally_infeasible':bool(structurally_infeasible)})
      final.append(event);run.note(f'controller row {n+1}/{len(selected)} site {site} budget {budget} {method}: {reason}')
   del cache,enc,native
  pd.DataFrame(final).to_parquet(run.path/'per_prompt_effects.parquet',index=False)
  pd.DataFrame(trajectory).to_parquet(run.path/'trajectory.parquet',index=False)
  cell['table'].iloc[selected].to_parquet(run.path/'rows.parquet',index=False)
  write_json(run.path/'undefined.json',exclusions)
  write_json(run.path/'scope.json',{'prepared_run':str(prep),'partition':'development','reportable':not args.smoke,'revision':2,
     'budgets':budgets,'target_absolute_margin':.25,'max_updates':5,'relative_trust_radius':.005,'probability_tolerance':.01,
     'gradient':'native current-intervention state','forward':'suffix with every-iteration full vocabulary parity','selected_users':args.users,
     'n_valid_users':int(pd.DataFrame(final).typed_user.nunique()),'n_outcomes':len(final),'baseline_prediction_gradient_source':str(parent)})
  write_json(ROOT/'data/controller_latest.json',{'path':str(run.path)})

if __name__=='__main__':main()
