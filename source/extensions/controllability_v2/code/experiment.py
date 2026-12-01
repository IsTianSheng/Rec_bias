"""Deterministic activation experiments; checkpoint only complete prompt/site/groups."""
from lib import *
import argparse,fcntl,math
import numpy as np,pandas as pd
from scipy.special import expit,logsumexp
from geometry import group_state,unit,effect_record
from suffix_execution import capture_suffix_inputs,suffix_logits
from live import edit_hook
from run_endpoint_controller import current_gradient,realize_request
from controller_math import minimum_step,limit_update

def projected(gq,gm):
 q=unit(gq);return gm.copy() if q is None else gm-(gm@q)*q

def admitted(state,head,epsilon=.01,tau=0.):
 p=expit(state['q']);a=int(head.sum());b=len(head)-a
 return bool(p-epsilon<=expit(np.log(a)-tau)) if state['head_choice'] else bool(p+epsilon>=expit(tau-np.log(b)))

def features(h,gq,gm,state,head,tau=.25):
 hn=np.linalg.norm(h);qn=np.linalg.norm(gq);mn=np.linalg.norm(gm);pn=np.linalg.norm(projected(gq,gm))
 matrix=np.stack([gq/max(qn,1e-30),gm/max(mn,1e-30)]);singular=np.linalg.svd(matrix,compute_uv=False)
 eta=min(1.,float(pn/max(mn,1e-30)))
 return {'q0':state['q'],'p0':float(expit(state['q'])),'abs_margin':abs(state['margin']),'initial_head':int(state['head_choice']),'nhead':int(head.sum()),'hn_gm':float(hn*mn),'hn_gq':float(hn*qn),'eta':eta,'normalized_condition':float(min(singular[0]/max(singular[-1],1e-15),1e15)),'margin_cost':float(min((abs(state['margin'])+tau)/max(hn*mn,1e-30),1e20)),'role_cost':float(min((abs(state['margin'])+tau)/max(hn*pn,1e-30),1e20)),'weak_admitted':admitted(state,head),'strict_admitted':admitted(state,head,tau=tau)}

class Engine:
 def __init__(self,lm,enc,cache,site,tids,head):
  import torch
  self.lm,self.enc,self.cache,self.site,self.tids,self.head=lm,enc,cache,site,tids,head
  self.raw=cache['states'][site];self.h=self.raw[0,-1].float().cpu().numpy().astype(float);self.hn=float(np.linalg.norm(self.h))
  self.mask=torch.tensor(head,device='cuda:0');self.suffix_calls=self.native_calls=self.backward_calls=0
 def evaluate(self,request,budget,gradient):
  import torch
  torch.cuda.synchronize();start=time.monotonic()
  request,actual,shrinks=realize_request(self.h,request,budget*self.hn,self.raw.dtype,'cuda:0')
  rb=np.zeros((4,len(self.h)),np.float32);rb[:3]=request
  original=self.raw[:,-1,:].detach().float();written=(original+torch.tensor(rb,device='cuda:0')).to(self.raw.dtype)
  with torch.set_grad_enabled(gradient):
   leaf=written.float().detach().requires_grad_(gradient);state=self.raw.clone();state[:,-1,:]=leaf.to(self.raw.dtype)
   full=suffix_logits(self.lm,self.site,state,self.cache);z=full[:,-1,self.tids].float();current=z[0].detach().cpu().numpy().astype(float);s=group_state(current,self.head)
   if gradient:
    q=(torch.logsumexp(z[:3,self.mask],1)-torch.logsumexp(z[:3,~self.mask],1)).sum()
    gq=torch.autograd.grad(q,leaf,retain_graph=True)[0][0].detach().cpu().numpy().astype(float)
    margin=(z[:3,s['head_winner']]-z[:3,s['tail_winner']]).sum()
    gm=torch.autograd.grad(margin,leaf)[0][0].detach().cpu().numpy().astype(float);self.backward_calls+=2
   else:gq=gm=None
  self.suffix_calls+=1
  if np.linalg.norm(actual)>budget*self.hn+1e-6:raise RuntimeError('actual norm exceeds radius')
  all_z=full[0,-1].detach().float();log_normalizer=float(torch.logsumexp(all_z,0));top=int(all_z.argmax())
  label_mass=float(np.exp(logsumexp(current)-log_normalizer));full_head_mass=float(np.exp(logsumexp(current[self.head])-log_normalizer))
  torch.cuda.synchronize()
  return {'request':request,'actual':actual,'z':current,'state':s,'gq':gq,'gm':gm,'_full':full.detach(),'seconds':time.monotonic()-start,'label_mass':label_mass,'full_head_mass':full_head_mass,'top_is_label':top in self.tids.tolist(),'top_label_head':bool(self.head[self.tids.tolist().index(top)]) if top in self.tids.tolist() else None,'log_normalizer':log_normalizer,'shrinks':shrinks}
 def audit(self,result):
  import torch
  rb=np.zeros((4,len(self.h)),np.float32);rb[:3]=result['request'];store={}
  with torch.no_grad(),edit_hook(self.lm.model.layers[self.site-1],rb,store=store):native=self.lm(**self.enc,use_cache=False,logits_to_keep=1).logits
  self.native_calls+=1
  if not torch.equal(native,result['_full']):raise RuntimeError('final native/suffix full-vocabulary mismatch')
  if not np.array_equal(store['actual_delta'][0].cpu().numpy().astype(float),result['actual']):raise RuntimeError('actual writeback mismatch')
 def audit_gradients(self,zero):
  import torch
  rb=np.zeros((4,len(self.h)),np.float32);store={}
  with torch.enable_grad(),current_gradient(self.lm.model.layers[self.site-1],rb,store):
   full=self.lm(**self.enc,use_cache=False,logits_to_keep=1).logits;z=full[:,-1,self.tids].float();s=zero['state']
   q=(torch.logsumexp(z[:3,self.mask],1)-torch.logsumexp(z[:3,~self.mask],1)).sum()
   gq=torch.autograd.grad(q,store['leaf'],retain_graph=True)[0][0].detach().cpu().numpy().astype(float)
   m=(z[:3,s['head_winner']]-z[:3,s['tail_winner']]).sum()
   gm=torch.autograd.grad(m,store['leaf'])[0][0].detach().cpu().numpy().astype(float)
  self.native_calls+=1;self.backward_calls+=2
  if not torch.equal(full.detach(),zero['_full']):raise RuntimeError('native gradient forward mismatch')
  if not np.array_equal(gq,zero['gq']) or not np.array_equal(gm,zero['gm']):raise RuntimeError('native/suffix endpoint gradients differ')


def matched_mask(z,head,seed,row,draws=512):
 state=group_state(z,head);s0=state['head_choice'];p0=expit(state['q']);m0=abs(state['margin']);rng=np.random.default_rng(np.random.SeedSequence([seed,int(row)]))
 best=None;winner=int(np.argmax(z));other_indices=np.array([i for i in range(len(head)) if i!=winner]);size=int(head.sum())-int(s0)
 if math.comb(len(other_indices),size)<=1:
  return None,{'structurally_unavailable':True,'reason':'unique same-size partition retaining winner group','matching_draws':0}
 for _ in range(draws):
  other=np.zeros(len(head),bool);other[winner]=s0;other[rng.choice(other_indices,size,replace=False)]=True
  if np.array_equal(other,head):continue
  s=group_state(z,other)
  if s['head_choice']!=s0:continue
  dp=abs(expit(s['q'])-p0);dm=abs(abs(s['margin'])-m0);distance=(dp/.05)**2+(dm/.25)**2
  if best is None or distance<best[0]:best=(distance,other,dp,dm)
 if best is None:raise RuntimeError('no same-winner matched partition')
 return best[1],{'matching_phead_gap':float(best[2]),'matching_abs_margin_gap':float(best[3]),'within_calipers':bool(best[2]<=.05 and best[3]<=.25),'match_distance':float(best[0]),'matching_draws':draws}


def context(engine,meta,pop,head,design,profile,probe,random_group,choices=None):
 zero=engine.evaluate(np.zeros_like(engine.h),.05,True);engine.audit_gradients(zero)
 gq0,gm0=zero['gq'],zero['gm'];s0=zero['state'];sign=1. if s0['head_choice'] else -1.;p0=float(expit(s0['q']));q0=s0['q'];hn=engine.hn
 geom=features(engine.h,gq0,gm0,s0,head);pm=projected(gq0,gm0);direction=unit(pm)
 outcomes=[];trace=[];requests=[];actuals=[]
 def save(result,method,budget,dose,calls,updates,reason):
  engine.audit(result)
  item=effect_record(zero['z'],result['z'],head,pop,int(meta.positive_position),float(meta.mainstream),gq0,gm0,result['actual'])
  st=result['state'];flipped=st['head_choice']!=s0['head_choice'];delta=float(expit(st['q']))-p0
  item.update(method=method,budget=float(budget),dose=dose,updates=int(updates),suffix_calls=int(calls),native_audit_calls=1,reason=reason,primary=int(flipped and abs(delta)<=.01),strict=int(flipped and abs(delta)<=.01 and sign*st['margin']<=-.25),margin=st['margin'],q=st['q'],candidate_logits=result['z'].tolist(),baseline_candidate_logits=zero['z'].tolist(),head=head.tolist(),relative_actual_norm=float(np.linalg.norm(result['actual'])/hn),label_mass=result['label_mass'],baseline_label_mass=zero['label_mass'],full_head_mass=result['full_head_mass'],baseline_full_head_mass=zero['full_head_mass'],unrestricted_top_is_label=result['top_is_label'],unrestricted_top_label_head=result['top_label_head'],log_normalizer=result['log_normalizer'],native_full_vocab_parity=True,execution_profile=profile,actual_norm_shrinks=int(result['shrinks']))
  for eps in design['sensitivity_epsilon']:
   item['primary_eps_'+str(eps)]=int(flipped and abs(delta)<=eps)
  index=len(outcomes);item['vector_index']=index;outcomes.append(item);requests.append(result['request']);actuals.append(result['actual'])
 def measure_transition(before,result,u,method,budget,iteration):
  dq=result['state']['q']-before['state']['q'];dm=result['state']['margin']-before['state']['margin'];d=result['actual']-before['actual'];gq=before['gq'];gm=before['gm'];old=before['state'];held=result['z'][old['head_winner']]-result['z'][old['tail_winner']]
  trace.append({'method':method,'budget':budget,'iteration':iteration,'q':result['state']['q'],'margin':result['state']['margin'],'phead':float(expit(result['state']['q'])),'candidate_logits':result['z'].tolist(),'relative_actual_norm':float(np.linalg.norm(result['actual'])/hn),'q_requested_linear':float(gq@u),'q_actual_linear':float(gq@d),'q_writeback':float(gq@(d-u)),'q_propagation':float(dq-gq@d),'q_error':float(dq-gq@u),'margin_writeback':float(gm@(d-u)),'margin_held_propagation':float(held-old['margin']-gm@d),'margin_switch':float(result['state']['margin']-held),'margin_error':float(dm-gm@u),'active_pair_changed':bool((old['head_winner'],old['tail_winner'])!=(result['state']['head_winner'],result['state']['tail_winner']))})
 doses=design['doses'] if profile=='full' else ([choices['projected_dose']] if profile=='primary' else [.005,.02])
 dirs={'projected_oneshot':direction}
 if not random_group and profile!='primary':dirs['margin_oneshot']=unit(gm0)
 if not random_group and profile=='full':
  for seed in design['seeds']:
   v=unit(np.random.default_rng(seed).normal(size=len(engine.h)))
   dirs['random_'+str(seed)]=v*(1 if gm0@v>=0 else -1)
   if probe and direction is not None:
    v=projected(gq0,v);v=unit(v-(v@direction)*direction)
    if v is not None:
     dirs['null_half_'+str(seed)]=.5*direction+np.sqrt(.75)*v;dirs['null_orth_'+str(seed)]=v
 for method,vector in dirs.items():
  ds=design['random_doses'] if method.startswith(('random_','null_')) else doses
  for dose in ds:
   constrained=method!='margin_oneshot' and not method.startswith('random_')
   if vector is None or (constrained and not geom['weak_admitted']):result=zero;reason='degenerate' if vector is None else 'necessary_bound_abstention';calls=0
   else:
    req=-sign*dose*hn*vector;result=engine.evaluate(req,dose,False);calls=1;reason='single_step';measure_transition(zero,result,req,method,dose,1)
   save(result,method,dose,dose,calls,int(calls>0),reason)
 methods=['joint','iter_projected','penalty_1','penalty_10','margin_feedback'] if not random_group else ['joint']
 if profile=='primary':methods=['joint','iter_projected',choices['penalty_method'],'margin_feedback']
 budgets=design['budgets'] if not random_group and profile=='full' else [.05]
 steps=3 if profile=='quick' else design['updates']
 for budget in budgets:
  for method in methods:
   result=zero;calls=0;updates=0;reason='update_limit';constrained=method!='margin_feedback'
   if constrained and not geom['weak_admitted']:reason='necessary_bound_abstention'
   else:
    for iteration in range(1,steps+1):
     st=result['state'];margin_gap=max(sign*st['margin']+.25,0.)
     if sign*st['margin']<=-.25 and (not constrained or abs(expit(st['q'])-p0)<=.01):reason='strict_accept';break
     gq,gm=result['gq'],result['gm']
     if method=='joint':u,_=minimum_step(gq,gm,q0-st['q'],-sign*.25-st['margin'])
     elif method=='iter_projected':
      pg=projected(gq,gm);n=np.linalg.norm(pg)
      if n<1e-10:reason='degenerate';break
      u=-sign*margin_gap*pg/(n*n)
     elif method.startswith('penalty_'):
      weight=float(method.split('_')[1]);gradient=sign*margin_gap*gm+weight*(st['q']-q0)*gq;v=unit(gradient)
      if v is None:reason='stationary';break
      u=-design['trust_radius']*hn*v
     else:
      n=np.linalg.norm(gm)
      if n<1e-10:reason='degenerate';break
      u=-sign*margin_gap*gm/(n*n)
     request=limit_update(result['request'],u,design['trust_radius']*hn,budget*hn)
     requested_increment=request-result['request'];previous=result
     result=engine.evaluate(request,budget,iteration<steps);calls+=1;updates=iteration
     measure_transition(previous,result,requested_increment,method,budget,iteration)
     if np.array_equal(result['actual'],previous['actual']):reason='writeback_stall';break
    if sign*result['state']['margin']<=-.25 and (not constrained or abs(expit(result['state']['q'])-p0)<=.01):reason='strict_accept'
   save(result,method,budget,None,calls,updates,reason)
 return {'geometry':geom,'outcomes':outcomes,'trajectory':trace,'head':head.tolist(),'baseline_logits':zero['z'].tolist(),'baseline_label_mass':zero['label_mass'],'native_calls':engine.native_calls,'suffix_calls':engine.suffix_calls,'backward_calls':engine.backward_calls}, {'h':engine.h,'gq':gq0,'gm':gm0,'requests':np.asarray(requests,dtype=np.float32),'actual_deltas':np.asarray(actuals,dtype=np.float32)}


def main():
 ap=argparse.ArgumentParser();ap.add_argument('--dataset',required=True,choices=['ml1m','amazon_beauty']);ap.add_argument('--model',required=True,choices=['Qwen3-8B','Llama-3.1-8B-Instruct']);ap.add_argument('--unlock-test',action='store_true');ap.add_argument('--split',required=True,choices=['smoke','calibration','evaluation','transfer']);args=ap.parse_args()
 import torch
 from transformers import AutoModelForCausalLM,AutoTokenizer
 lock=(ROOT/'data/supervision/active.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 design=read_json(EXT/'protocol/design.json');release=verify_release() if args.split!='smoke' else None
 choices=None
 if args.split in ['evaluation','transfer']:
  if not args.unlock_test:raise RuntimeError('test locked: explicit --unlock-test and frozen release required')
  test_release=read_json(EXT/'protocol/test_release.json')
  if test_release['extension_release_sha256']!=sha(EXT/'protocol/release.json') or test_release['calibration_release_sha256']!=sha(EXT/'protocol/calibration_release.json'):raise RuntimeError('test release identity mismatch')
  cal=read_json(EXT/'protocol/calibration_release.json')
  if cal['extension_release_sha256']!=sha(EXT/'protocol/release.json'):raise RuntimeError('calibration release mismatch')
  for p,h in cal['files'].items():
   if sha(EXT/p)!=h:raise RuntimeError('calibration artifact drift')
  import joblib
  choices=joblib.load(EXT/'outputs/calibration_models'/(args.dataset+'__'+args.model+'.joblib'))['choices']['0.05']
 if not torch.cuda.is_available() or torch.cuda.mem_get_info()[0]<24*1024**3:raise RuntimeError('free GPU required; no displacement')
 torch.set_num_threads(4);torch.use_deterministic_algorithms(True);torch.backends.cuda.matmul.allow_tf32=False;torch.manual_seed(20240617);torch.cuda.manual_seed_all(20240617)
 ds=design['datasets'][args.dataset];prep=Path(ds['prepared']);table=pd.read_parquet(prep/'rows.parquet');source=data_dir(args.dataset)/'prompts.jsonl'
 prompts=[json.loads(line) for line in source.read_text().splitlines()];assert table.id.tolist()==[p['id'] for p in prompts]
 with np.load(prep/'metadata.npz',allow_pickle=False) as z:heads,pops=z['head'],z['pop']
 split='evaluation' if args.split=='transfer' else args.split;users=ds['users'][split]
 if args.split=='transfer':users=users[:design['transfer_evaluation_users']]
 rows=table.loc[table.typed_user.isin(users)]
 if args.split=='smoke':rows=rows.drop_duplicates('typed_user').iloc[:1]
 assert (rows.partition==('test' if args.split in ['evaluation','transfer'] else 'development')).all()
 md=model_dir(args.model);log('Loading existing local '+str(md))
 tok=AutoTokenizer.from_pretrained(str(md),local_files_only=True,trust_remote_code=False)
 ids=[tok.encode(v,add_special_tokens=False) for v in 'ABCDEFGHIJKLMNOPQRST'];assert all(len(v)==1 for v in ids) and len({v[0] for v in ids})==20
 tids=torch.tensor([v[0] for v in ids],device='cuda:0')
 lm=AutoModelForCausalLM.from_pretrained(str(md),local_files_only=True,trust_remote_code=False,dtype=torch.bfloat16,attn_implementation='sdpa').cuda().eval();lm.requires_grad_(False)
 L=len(lm.model.layers);sites=[round(L*.5),round(L*.9)] if args.split=='transfer' else [round(L*.75)]
 identity=digest({'sources':sources(),'design':sha(EXT/'protocol/design.json'),'release':sha(EXT/'protocol/release.json') if release else None,'dataset':args.dataset,'model':args.model,'split':args.split,'sites':sites})
 out=EXT/'outputs'/args.split/args.dataset/args.model
 if args.split=='smoke':out=out/identity[:12]
 out.mkdir(parents=True,exist_ok=True)
 rp=out/'run_record.json'
 if rp.exists() and read_json(rp)['identity']!=identity:raise RuntimeError('run identity differs; archive before starting a new version')
 record={'identity':identity,'dataset':args.dataset,'model':args.model,'split':args.split,'status':'running','started_utc':now(),'pid':os.getpid(),'environment':environment(),'selected_users':len(users),'selected_prompts':len(rows),'total_contexts_expected':0,'completed_contexts':0,'undefined':[],'model_weights_downloaded':False,'original_test_opened':args.split in ['evaluation','transfer']}
 write_json(rp,record);done=0
 try:
  for _,meta in rows.iterrows():
   row=int(meta.row);true_head=heads[row];pop=pops[row]
   if not true_head.any() or true_head.all():record['undefined'].append({'row':row,'typed_user':meta.typed_user,'reason':'single_group'});write_json(rp,record);continue
   group_keys=['head20']
   if args.split not in ['transfer','smoke'] and users.index(meta.typed_user)<design['random_group_users']:group_keys += ['matched_'+str(seed) for seed in design['seeds']]
   expected=len(sites)*len(group_keys);record['total_contexts_expected']+=expected
   if all(restore(out/'parts',f'row{row}_site{site}_{group}',identity) is not None for site in sites for group in group_keys):
    done+=expected;record.update(completed_contexts=done,heartbeat_utc=now());write_json(rp,record);log(f'restored {args.split}/{args.dataset}/{args.model} row={row}, committed={done}');continue
   p=prompts[row];kwargs={'enable_thinking':False} if args.model.startswith('Qwen') else {}
   text=tok.apply_chat_template([{'role':'user','content':p['prompt']}],tokenize=False,add_generation_prompt=True,**kwargs)+'The best option is <';tokens=tok(text,add_special_tokens=False)['input_ids']
   if len(tokens)>4096:raise RuntimeError('no silent truncation')
   enc={'input_ids':torch.tensor([tokens]*4,device='cuda:0'),'attention_mask':torch.ones((4,len(tokens)),dtype=torch.long,device='cuda:0')};cache={}
   with torch.no_grad(),capture_suffix_inputs(lm,sites,cache):native=lm(**enc,use_cache=False,logits_to_keep=1).logits
   with torch.no_grad():repeat=lm(**enc,use_cache=False,logits_to_keep=1).logits
   if not torch.equal(native,repeat) or not torch.equal(native[:3],native[:1].expand(3,-1,-1)):raise RuntimeError('baseline repeat/replica mismatch')
   baseline=native[0,-1,tids].float().cpu().numpy().astype(float)
   for site in sites:
    for group in group_keys:
     key=f'row{row}_site{site}_{group}'
     if restore(out/'parts',key,identity) is not None:done+=1;continue
     if group=='head20':head=true_head;matching={}
     else:head,matching=matched_mask(baseline,true_head,int(group.split('_')[1]),row,design['random_group_draws'])
     if head is None:
      payload={'undefined_random_group':True,'matching':matching,'outcomes':[],'trajectory':[],'native_calls':0,'seconds':0.,'dataset':args.dataset,'model':args.model,'split':args.split,'row':row,'id':meta.id,'typed_user':meta.typed_user,'site':site,'group':group}
      checkpoint(out/'parts',key,identity,payload,{});done+=1;record.update(completed_contexts=done,heartbeat_utc=now());write_json(rp,record);log('Ledger: no distinct same-winner partition '+key);continue
     engine=Engine(lm,enc,cache,site,tids,head);log(f'context start {args.split}/{args.dataset}/{args.model} row={row} site={site} group={group}')
     profile='quick' if args.split=='smoke' else ('primary' if group=='head20' and (args.split=='transfer' or (args.split=='evaluation' and users.index(meta.typed_user)>=design['full_grid_evaluation_users'])) else 'full')
     probe_limit=design['evaluation_direction_probe_users'] if split=='evaluation' else design['direction_probe_users']
     started=time.monotonic();payload,arrays=context(engine,meta,pop,head,design,profile,users.index(meta.typed_user)<probe_limit,group!='head20',choices)
     payload.update(dataset=args.dataset,model=args.model,split=args.split,row=row,id=meta.id,typed_user=meta.typed_user,site=site,group=group,input_ids=tokens,rendered_prompt=text,matching=matching,seconds=time.monotonic()-started)
     checkpoint(out/'parts',key,identity,payload,arrays);done+=1;record.update(completed_contexts=done,heartbeat_utc=now(),last_context=key);write_json(rp,record)
     log(f'committed {key}; suffix={engine.suffix_calls}, native={engine.native_calls}, wall={payload["seconds"]:.1f}s')
   del cache,native,repeat
  record.update(status='success',finished_utc=now(),completed_contexts=done);write_json(rp,record);log(f'COMPLETE {args.split}/{args.dataset}/{args.model}: {done} contexts')
 except BaseException as e:
  record.update(status='failed',error=repr(e),failed_utc=now());write_json(rp,record);raise

if __name__=='__main__':main()
