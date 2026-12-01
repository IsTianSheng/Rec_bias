"""Calibration-only model fitting, followed by frozen held-user evaluation."""
from lib import *
import argparse
import numpy as np,pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.metrics import roc_auc_score,average_precision_score
import joblib,shutil

BASE=['p0','abs_margin','nhead','log_margin_cost','initial_head']
AUG=BASE+['neg_log_eta']

def frames(split,ds,model):
 path=EXT/'outputs'/split/ds/model;rp=read_json(path/'run_record.json')
 if rp['status']!='success':raise RuntimeError('incomplete cell: '+str(path))
 outcomes=[];traces=[]
 for marker in sorted((path/'parts').glob('*.commit.json')):
  key=marker.name.removesuffix('.commit.json');p=restore(path/'parts',key,rp['identity'])
  if p.get('undefined_random_group'):continue
  g=p['geometry'];g.update(log_margin_cost=float(np.log(max(g['margin_cost'],1e-15))),neg_log_eta=float(-np.log(max(g['eta'],1e-12))))
  common={k:p[k] for k in ['dataset','model','split','row','id','typed_user','site','group']};common.update(g);common.update(p['matching'])
  outcomes.extend(dict(common,**v) for v in p['outcomes']);traces.extend(dict(common,**v) for v in p['trajectory'])
 f=pd.DataFrame(outcomes);t=pd.DataFrame(traces)
 if f.duplicated(['row','site','group','method','budget']).any():raise RuntimeError('duplicate experimental endpoint')
 return f,t

def weights(f):
 counts=f.groupby('typed_user').typed_user.transform('size').to_numpy();return 1/counts

def score(y,p,w):
 y=np.asarray(y);p=np.asarray(p);w=np.asarray(w)
 return {'brier':float(np.average((p-y)**2,weights=w)),'auc':float(roc_auc_score(y,p,sample_weight=w)) if len(np.unique(y))>1 else None,'average_precision':float(average_precision_score(y,p,sample_weight=w)) if y.sum()>0 else None}

def predict(bundle,name,x):
 p=np.full(len(x),bundle[name+'_constant']) if bundle[name+'_model'] is None else bundle[name+'_model'].predict_proba(x[BASE if name=='base' else AUG].to_numpy(float))[:,1]
 return p*x.strict_admitted.to_numpy(float)

def calibrate():
 release=verify_release();design=read_json(EXT/'protocol/design.json');destination=EXT/'outputs/calibration_models';destination.mkdir(exist_ok=True)
 if (EXT/'protocol/calibration_release.json').exists():
  log('Calibration already frozen; preserving fitted choices.');return
 receipts=[]
 for ds in design['datasets']:
  for model in design['models']:
   f,_=frames('calibration',ds,model);f=f[f.group=='head20'].copy();choices={}
   for budget in design['budgets']:
    grid=f[(f.method=='projected_oneshot')&(f.budget<=budget)]
    means=grid.groupby(['dose','typed_user']).primary.mean().groupby('dose').mean()
    dose=float(sorted(means.index,key=lambda a:(-means[a],a))[0])
    penalty=f[(f.budget==budget)&f.method.isin(['penalty_1','penalty_10'])].groupby(['method','typed_user']).primary.mean().groupby('method').mean()
    method=sorted(penalty.index,key=lambda a:(-penalty[a],a))[0]
    choices[str(budget)]={'projected_dose':dose,'penalty_method':method,'dose_calibration_success':float(means[dose]),'penalty_calibration_success':float(penalty[method])}
   target=f[(f.method=='joint')&(f.budget==.05)].copy();gated=target[target.strict_admitted].copy();bundle={'choices':choices,'features':{'base':BASE,'augmented':AUG},'target':'joint strict at budget0.05','n_users':int(target.typed_user.nunique()),'gate_fit_contexts':len(gated)}
   for name,cols in [('base',BASE),('aug',AUG)]:
    if len(gated)==0 or gated.strict.nunique()<2:
     bundle[name+'_model']=None;bundle[name+'_constant']=float((gated.strict.sum()+1)/(len(gated)+2))
    else:
     fit=make_pipeline(StandardScaler(),LogisticRegression(C=1.,max_iter=2000,random_state=20240617))
     fit.fit(gated[cols].to_numpy(float),gated.strict.to_numpy(int),logisticregression__sample_weight=weights(gated))
     bundle[name+'_model']=fit;bundle[name+'_constant']=None
   hard={}
   for col in ['margin_cost','role_cost']:
    costs=target[col].to_numpy(float);gate=target.strict_admitted.to_numpy(bool);y=target.strict.to_numpy(int);w=weights(target)
    candidates=np.unique(np.r_[[-1.],np.quantile(costs,[q/100 for q in range(101)])])
    best=min(candidates,key=lambda a:(np.average((((costs<=a)&gate).astype(float)-y)**2,weights=w),a))
    hard[col]=float(best)
   costs=target.margin_cost.to_numpy(float);gate=target.strict_admitted.to_numpy(bool);w=weights(target)
   desired=np.average(((target.role_cost.to_numpy(float)<=.05)&gate).astype(float),weights=w)
   candidates=np.unique(np.r_[[-1.],np.quantile(costs,np.linspace(0,1,201))])
   hard['margin_match_role_coverage']=float(min(candidates,key=lambda a:(abs(np.average(((costs<=a)&gate).astype(float),weights=w)-desired),a)))
   bundle['hard_rule_thresholds']=hard
   prefix=ds+'__'+model;file=destination/(prefix+'.joblib');joblib.dump(bundle,file)
   receipt={'dataset':ds,'model':model,'choices':choices,'hard_rule_thresholds':hard,'training_users':int(target.typed_user.nunique()),'training_strict_contexts':int(target.strict.sum()),'event_users':int(target.loc[target.strict==1,'typed_user'].nunique()),'gated_contexts':len(gated),'in_sample_metrics_for_diagnostics_only':{name:score(target.strict,predict(bundle,name,target),weights(target)) for name in ['base','aug']},'fallback':{name:bundle[name+'_model'] is None for name in ['base','aug']}}
   write_json(destination/(prefix+'.json'),receipt);receipts.append(receipt)
 write_json(destination/'calibration_summary.json',receipts)
 # Freeze source-domain bundles without inspecting source evaluation results.
 source_ext=EXT.parent/'controllability_v2';source_release=read_json(source_ext/'protocol/calibration_release.json')
 if source_release['extension_release_sha256']!=sha(source_ext/'protocol/release.json'):raise RuntimeError('source calibration release mismatch')
 for p,h in source_release['files'].items():
  if sha(source_ext/p)!=h:raise RuntimeError('source calibration artifact drift')
 source_dest=EXT/'outputs/source_models';source_dest.mkdir(exist_ok=True)
 source_inputs={str(source_ext/'protocol/calibration_release.json'):sha(source_ext/'protocol/calibration_release.json')}
 for ds in design['datasets']:
  for model in design['models']:
   src=source_ext/'outputs/calibration_models'/(design['external_source_map'][ds]+'__'+model+'.joblib')
   dest=source_dest/(ds+'__'+model+'.joblib');shutil.copyfile(src,dest)
   if sha(src)!=sha(dest):raise RuntimeError('source predictor copy mismatch')
   source_inputs[str(src)]=sha(src)
 files={str(p.relative_to(EXT)):sha(p) for p in sorted(destination.glob('*'))}
 files.update({str(p.relative_to(EXT)):sha(p) for p in sorted(source_dest.glob('*'))})
 write_json(EXT/'protocol/calibration_release.json',{'created_utc':now(),'extension_release_sha256':sha(EXT/'protocol/release.json'),'sources':sources(),'fit_partition':'calibration only; no evaluation outcomes read','source_inputs':source_inputs,'source_map':design['external_source_map'],'files':files})
 log('FROZEN calibration choices and probability models for four cells.')

def paired_ci(values,draws=50000,seed=401,alpha=.05/20):
 """Positive effects indicate policy gain or baseline-minus-augmented Brier reduction."""
 x=np.asarray(values,float);rng=np.random.default_rng(seed);res=[]
 for start in range(0,draws,500):
  inds=rng.integers(0,len(x),size=(min(500,draws-start),len(x)));res.append(x[inds].mean(axis=1))
 lo,hi=np.quantile(np.concatenate(res),[alpha/2,1-alpha/2]);sd=float(x.std(ddof=1)) if len(x)>1 else 0.
 return {'point':float(x.mean()),'ci':[float(lo),float(hi)],'n_users':len(x),'paired_sd':sd,'standardized_paired_effect':float(x.mean()/sd) if sd>0 else None}

def analyze():
 verify_release();design=read_json(EXT/'protocol/design.json');cal=read_json(EXT/'protocol/calibration_release.json')
 for p,h in cal['files'].items():
  if sha(EXT/p)!=h:raise RuntimeError('calibration model drift')
 summaries=[];contrasts=[];predictions=[];policies=[];diagnostics=[];randoms=[];dose_curves=[];conditions=[];transfers=[];random_pairs=[]
 for ds in design['datasets']:
  for model in design['models']:
   f,t=frames('evaluation',ds,model);primary=f[f.group=='head20'].copy();bundle=joblib.load(EXT/'outputs/calibration_models'/(ds+'__'+model+'.joblib'));choice=bundle['choices']['0.05']
   target=primary[(primary.method=='joint')&(primary.budget==.05)].copy();y=target.strict.to_numpy(int);w=weights(target)
   compare={'base':predict(bundle,'base',target),'aug':predict(bundle,'aug',target),'always_failure':np.zeros(len(target)),'necessary_gate':target.strict_admitted.to_numpy(float)}
   for col in ['margin_cost','role_cost']:
    compare[col+'_original']=((target[col]<=.05)&target.strict_admitted).to_numpy(float)
    compare[col+'_calibrated']=((target[col]<=bundle['hard_rule_thresholds'][col])&target.strict_admitted).to_numpy(float)
   compare['margin_matched_role_coverage']=((target.margin_cost<=bundle['hard_rule_thresholds']['margin_match_role_coverage'])&target.strict_admitted).to_numpy(float)
   for name,p in compare.items():
    for region,mask in [('all',np.ones(len(target),bool)),('strict_gate',target.strict_admitted.to_numpy(bool))]:
     result=score(y[mask],p[mask],w[mask]) if mask.any() else {'brier':None,'auc':None,'average_precision':None}
     predictions.append({'dataset':ds,'model':model,'predictor':name,'region':region,**result})
   target['base_probability']=compare['base'];target['aug_probability']=compare['aug'];target['brier_gain']=(compare['base']-y)**2-(compare['aug']-y)**2
   effect=target.groupby('typed_user').brier_gain.mean();contrasts.append({'dataset':ds,'model':model,'contrast':'base_minus_augmented_brier','seeds':{str(seed):paired_ci(effect,seed=seed) for seed in design['bootstrap_seeds']}})
   source_bundle=joblib.load(EXT/'outputs/source_models'/(ds+'__'+model+'.joblib'))
   source_base=predict(source_bundle,'base',target);source_aug=predict(source_bundle,'aug',target)
   for name,p in [('source_base',source_base),('source_aug',source_aug)]:
    predictions.append({'dataset':ds,'model':model,'predictor':name,'region':'all',**score(y,p,w)})
   target['source_base_probability']=source_base;target['source_aug_probability']=source_aug
   target['source_brier_gain']=(source_base-y)**2-(source_aug-y)**2
   source_effect=target.groupby('typed_user').source_brier_gain.mean()
   contrasts.append({'dataset':ds,'model':model,'contrast':'source_base_minus_augmented_brier','seeds':{str(seed):paired_ci(source_effect,seed=seed) for seed in design['bootstrap_seeds']}})
   joint=target.set_index(['row','site']).primary
   control=[('calibrated_one_shot',primary[(primary.method=='projected_oneshot')&(primary.dose==choice['projected_dose'])]),('iter_projected',primary[(primary.method=='iter_projected')&(primary.budget==.05)]),('calibrated_penalty',primary[(primary.method==choice['penalty_method'])&(primary.budget==.05)])]
   for label,x in control:
    z=target[['row','site','typed_user','primary']].merge(x[['row','site','primary']],on=['row','site'],validate='one_to_one',suffixes=('_joint','_control'))
    if len(z)!=len(target):raise RuntimeError('unpaired control grid')
    difference=(z.primary_joint-z.primary_control).groupby(z.typed_user).mean();contrasts.append({'dataset':ds,'model':model,'contrast':'joint_vs_'+label,'seeds':{str(seed):paired_ci(difference,seed=seed) for seed in design['bootstrap_seeds']}})
   metrics=['primary','strict','group_flip','delta_ndcg10','delta_hit1','delta_recall10','delta_history_calibration','relative_actual_norm','suffix_calls','native_audit_calls']+[c for c in primary if c.startswith('primary_eps_')]
   means=primary.groupby(['method','budget','typed_user'])[metrics].mean().groupby(['method','budget']).mean().reset_index();means['dataset']=ds;means['model']=model;counts=primary.groupby(['method','budget']).typed_user.nunique().rename('n_users').reset_index();means=means.merge(counts,on=['method','budget'],validate='one_to_one');policies.extend(means.to_dict('records'))
   if len(t):
    numeric=['q_writeback','q_propagation','q_error','margin_writeback','margin_held_propagation','margin_switch','margin_error','active_pair_changed']
    tt=t[t.group=='head20'].copy()
    for col in numeric[:-1]:tt[col]=tt[col].abs()
    d=tt.groupby(['method','budget','typed_user'])[numeric].mean().groupby(['method','budget']).mean().reset_index();d['dataset']=ds;d['model']=model;diagnostics.extend(d.to_dict('records'))
   r=f[(f.group!='head20')&(f.method=='joint')&(f.budget==.05)].copy()
   if len(r):
    for region,x in [('all_matched',r),('within_calipers',r[r.within_calipers==True])]:
     values=x.groupby('typed_user')[['primary','strict','matching_phead_gap','matching_abs_margin_gap']].mean().mean().to_dict() if len(x) else {}
     randoms.append({'dataset':ds,'model':model,'region':region,'n_users':int(x.typed_user.nunique()),'n_contexts':len(x),**values})
   for variable,bins in [('eta',[0.,.25,.5,.75,1.000001]),('abs_margin',[0.,.25,.5,1.,2.,1e20]),('p0',[0.,.1,.3,.5,.7,.9,1.000001])]:
    for index in range(len(bins)-1):
     x=target[(target[variable]>=bins[index])&(target[variable]<bins[index+1])]
     if len(x):conditions.append({'dataset':ds,'model':model,'variable':variable,'lower':bins[index],'upper':bins[index+1],'users':int(x.typed_user.nunique()),'contexts':len(x),'primary':float(x.groupby('typed_user').primary.mean().mean()),'strict':float(x.groupby('typed_user').strict.mean().mean())})
   transfer,_=frames('transfer',ds,model);transfer=transfer[(transfer.group=='head20')&(transfer.method=='joint')&(transfer.budget==.05)]
   transfer['base_probability']=predict(bundle,'base',transfer);transfer['aug_probability']=predict(bundle,'aug',transfer)
   for site,x in transfer.groupby('site'):
    transfers.append({'dataset':ds,'model':model,'site':int(site),'users':int(x.typed_user.nunique()),'primary':float(x.groupby('typed_user').primary.mean().mean()),'base':score(x.strict,x.base_probability,weights(x)),'aug':score(x.strict,x.aug_probability,weights(x))})
   if len(r):
    paired=r.merge(target[['row','site','primary']],on=['row','site'],suffixes=('_random','_head'),validate='many_to_one')
    paired['head_minus_random']=paired.primary_head-paired.primary_random
    for region,x in [('all',paired),('within_calipers',paired[paired.within_calipers==True])]:
     random_pairs.append({'dataset':ds,'model':model,'region':region,'users':int(x.typed_user.nunique()),'contexts':len(x),'head_minus_random':float(x.groupby('typed_user')['head_minus_random'].mean().mean()) if len(x) else None})
   target.drop(columns=['candidate_logits','baseline_candidate_logits','head']).to_parquet(EXT/'outputs'/(ds+'__'+model+'__held_predictions.parquet'),index=False)
   summaries.append({'dataset':ds,'model':model,'eligible_users':int(target.typed_user.nunique()),'contexts':len(target),'strict_events':int(y.sum()),'joint_primary':float(target.groupby('typed_user').primary.mean().mean()),'choices':choice})
 out=EXT/'outputs/analysis';out.mkdir(exist_ok=True)
 for name,values in [('policy_metrics',policies),('prediction_metrics',predictions),('transition_diagnostics',diagnostics),('random_group_metrics',randoms),('condition_strata',conditions),('paired_random_group_differences',random_pairs)]:pd.DataFrame(values).to_csv(out/(name+'.csv'),index=False)
 if len(contrasts)!=design['family_size']:raise RuntimeError('prespecified family incomplete')
 write_json(out/'layer_transfer.json',transfers);write_json(out/'confirmatory_contrasts.json',contrasts);write_json(out/'summary.json',{'status':'complete','scope':'new ML25M user confirmation against audited historical tables; Steam cross-domain replication with historical overlap disclosed','cells':summaries,'family_size':20,'all_prespecified_comparisons_retained':True,'original_test_opened':True,'dataset_scope':{ds:{'new_user_confirmation':c['new_user_confirmation'],'exploratory':c['exploratory'],'historical_selected_users':c['historical_selected_users']} for ds,c in design['datasets'].items()}})
 lines=['# 扩展实验结果','', '以下为冻结扩展的实际持出结果；未在扩展评估结果上调整算法或预测器。','', '| 数据 / 模型 | 有效用户 | 联合主事件 | 严格事件数 |','|---|---|---|---|']
 for s in summaries:lines.append(f"| {s['dataset']} / {s['model']} | {s['eligible_users']} | {s['joint_primary']:.2%} | {s['strict_events']} |")
 lines+=['','## 全部20项冻结比较','','正差表示联合成功提高或增强模型Brier降低；区间按20项family校正。','', '| 数据 / 模型 | 比较 | 效应 | seed401区间 |','|---|---|---|---|']
 for c in contrasts:
  v=c['seeds']['401'];lines.append(f"| {c['dataset']} / {c['model']} | {c['contrast']} | {v['point']:.5f} | [{v['ci'][0]:.5f}, {v['ci'][1]:.5f}] |")
 (out/'RESULTS.md').write_text('\n'.join(lines)+'\n');log('Held evaluation analysis complete, full20 contrasts retained.')

if __name__=='__main__':
 ap=argparse.ArgumentParser();ap.add_argument('action',choices=['calibrate','analyze']);args=ap.parse_args();calibrate() if args.action=='calibrate' else analyze()
