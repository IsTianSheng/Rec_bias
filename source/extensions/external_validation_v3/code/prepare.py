"""Build new cohorts from existing raw archives; no model results are read."""
from lib import *
import argparse,ast,gzip,re,shutil,zipfile
import numpy as np
import pandas as pd

RAW=ROOT.parent/'archive/round-7/data/raw'
TEMPLATE=("[INST]\nYou are a personalized recommender.\nUser history (most recent last):\n{history}\nCandidates:\n{candidates}\nTask: Select the item the user is most likely to interact with next.\nReturn only one option label from the candidate list.\n[/INST]\nThe best option is <")
SEEDS=[20240617,20240618,20240619]
BUILD_CODE_SHA=sha(__file__)

def order_users(users,dataset):
 return sorted(users,key=lambda u:hashlib.sha256(('external-validation-v3:'+dataset+':'+str(u)).encode()).hexdigest())

def historical_users(ds):
 path=ROOT.parent/'archive/round-7/data/processed'/ds/'core55'
 files=[path/(part+'.parquet') for part in ['train','val','test']]
 users=set()
 for p in files:users.update(pd.read_parquet(p,columns=['user_id']).user_id.astype(str))
 return users,{str(p):sha(p) for p in files}

def temporal_core(events,min_train_user=5,min_train_item=5):
 """Freeze two RAW endpoints first, then filter only TRAIN to convergence."""
 events=events.copy();events['raw_order']=np.arange(len(events),dtype=np.int64)
 events=events.drop_duplicates(['user_id','item_id','rating','timestamp'],keep='first')
 events=events.sort_values(['user_id','timestamp','raw_order'],kind='stable')
 sizes=events.groupby('user_id',sort=False,observed=True).user_id.transform('size')
 events=events.loc[sizes>=3].copy()
 reverse=events.groupby('user_id',sort=False,observed=True).cumcount(ascending=False)
 test=events.loc[reverse==0].copy();val=events.loc[reverse==1].copy();train=events.loc[reverse>=2].copy()
 raw_train_events=len(train);iterations=[]
 while True:
  before=len(train)
  cu=train.user_id.value_counts();ci=train.item_id.value_counts()
  train=train.loc[train.user_id.isin(cu.index[cu>=min_train_user])&train.item_id.isin(ci.index[ci>=min_train_item])].copy()
  iterations.append({'events':len(train),'users':int(train.user_id.nunique()),'items':int(train.item_id.nunique())})
  if len(train)==before:break
 if not len(train):raise RuntimeError(f'empty train-only user{min_train_user}/item{min_train_item} core')
 catalog=set(train.item_id);core_users=set(train.user_id)
 v=val.set_index('user_id');t=test.set_index('user_id')
 eligible=core_users&set(v.index[v.item_id.isin(catalog)])&set(t.index[t.item_id.isin(catalog)])
 assert train.groupby('user_id',observed=True).size().min()>=min_train_user and train.groupby('item_id',observed=True).size().min()>=min_train_item
 maxima=train.groupby('user_id',observed=True).timestamp.max()
 assert (maxima<=v.loc[maxima.index].timestamp).all()
 assert (v.timestamp<=t.loc[v.index].timestamp).all()
 return events,train,val,test,eligible,{'raw_train_events':raw_train_events,'train_only_iterations':iterations,'primary_users':len(eligible),'core_users':len(core_users),'cold_positive_users':len(core_users-eligible)}

def load_raw(ds):
 if ds=='ml25m':
  path=RAW/'ml-25m.zip'
  with zipfile.ZipFile(path) as z:
   with z.open('ml-25m/ratings.csv') as f:
    events=pd.read_csv(f,dtype={'userId':np.int32,'movieId':np.int32,'rating':np.float32,'timestamp':np.int64})
   with z.open('ml-25m/movies.csv') as f:movies=pd.read_csv(f,dtype={'movieId':np.int32})
  events=events.rename(columns={'userId':'user_id','movieId':'item_id'})
  # Intern repeated IDs rather than keeping millions of Python string objects.
  events['user_id']=pd.Categorical(events.user_id.astype(str))
  events['item_id']=pd.Categorical(events.item_id.astype(str))
  titles={str(r.movieId):str(r.title).replace('\n',' ').replace('\r',' ') for r in movies.itertuples()}
  return events,titles,{'raw_files':{str(path):sha(path)},'raw_events':len(events),'raw_users':int(events.user_id.nunique())}
 path=RAW/'australian_user_reviews.json.gz';items=RAW/'australian_users_items.json.gz'
 seen={};rows=[];bad=0;records=0
 pat=re.compile(r'Posted\s+([A-Z][a-z]+)\s+(\d{1,2}),\s+(\d{4})')
 months={m:i+1 for i,m in enumerate(['January','February','March','April','May','June','July','August','September','October','November','December'])}
 with gzip.open(path,'rt') as f:
  for line in f:
   d=ast.literal_eval(line);raw=d['user_id'];records+=1
   uid=re.sub(r'[^A-Za-z0-9]','',str(raw)) or 'u'+hashlib.sha1(str(raw).encode()).hexdigest()[:10]
   if uid in seen and seen[uid]!=raw:uid+=hashlib.sha1(str(raw).encode()).hexdigest()[:6]
   seen[uid]=raw
   for rv in d.get('reviews',[]):
    match=pat.search(rv.get('posted',''))
    if match is None:bad+=1;continue
    month,day,year=match.groups();stamp=int(year)*10000+months[month]*100+int(day)
    rows.append((uid,str(rv['item_id']),float(rv.get('recommend',True)),stamp))
 events=pd.DataFrame(rows,columns=['user_id','item_id','rating','timestamp'])
 needed=set(events.item_id);titles={}
 with gzip.open(items,'rt') as f:
  for line in f:
   d=ast.literal_eval(line)
   for item in d.get('items',[]):
    key=str(item['item_id'])
    if key in needed and item.get('item_name'):titles.setdefault(key,str(item['item_name']).strip().replace('\n',' ').replace('\r',' '))
   if needed<=titles.keys():break
 no_title=int((~events.item_id.isin(titles)).sum())
 events=events.loc[events.item_id.isin(titles)].copy()
 # Duplicate review exports do not create repeated interaction history.
 events['source_order']=np.arange(len(events));events=events.sort_values(['timestamp','source_order'],kind='stable').drop_duplicates(['user_id','item_id'],keep='last').drop(columns='source_order')
 return events,titles,{'raw_files':{str(p):sha(p) for p in [path,items]},'raw_user_records':records,'unparseable_dates':bad,'missing_title_events':no_title,'retained_events':len(events),'retained_users':int(events.user_id.nunique()),'target_semantics':'next review interaction; recommend=False remains an event'}

def verify_files(folder):
 manifest=read_json(folder/'dataset_manifest.json')
 if manifest['builder_sha256']!=BUILD_CODE_SHA:raise RuntimeError('builder changed: preserve old draft before rebuilding')
 for name,h in manifest['files'].items():
  if sha(folder/name)!=h:raise RuntimeError('dataset artifact drift: '+name)
 return manifest

def build(ds):
 target=data_dir(ds)
 if (target/'dataset_manifest.json').exists():return verify_files(target)
 stage=target.with_name(ds+'.building')
 if stage.exists():shutil.rmtree(stage)
 stage.mkdir(parents=True)
 log('CPU raw build '+ds);events,titles,lineage=load_raw(ds)
 # A title must be available before its event can enter either history or target.
 events=events.loc[events.item_id.isin(titles)].copy()
 minimum=5 if ds=='ml25m' else 3
 if ds=='steam':
  try:temporal_core(events)
  except RuntimeError as error:
   if not str(error).startswith('empty train-only'):raise
   write_json(EXT/'protocol/steam_strict5_availability.json',{'created_utc':now(),'status':'empty_train_only_5core','error':str(error),'new_gpu_outcomes_read':False,'raw_files':lineage['raw_files'],'original_plan_sha256':sha(EXT/'protocol/PLAN_before_steam_availability_amendment.md'),'amendment':'train-only user3/item3 exploratory replication; ML25M confirmation remains user5/item5'})
  else:raise RuntimeError('Steam availability changed; inspect amendment provenance')
 events,train,val,test,eligible,flow=temporal_core(events,minimum,minimum);log(ds+' train-only core '+str(flow))
 old,old_files=historical_users(ds);new=eligible-old
 population=new if ds=='ml25m' else eligible
 ordered=order_users(population,ds)
 if ds=='ml25m':
  if len(ordered)<2312:raise RuntimeError('insufficient new ML25M users; no silent sample-size changes')
  ns,nc,ne=8,256,2048
 else:
  if len(ordered)<64:raise RuntimeError('Steam 3-core eligible users <64; preserve availability finding, do not weaken core')
  ns=8;nc=min(256,max(8,int(.2*(len(ordered)-ns))));ne=min(1024,len(ordered)-ns-nc)
 sets={'smoke':ordered[:ns],'calibration':ordered[ns:ns+nc],'evaluation':ordered[ns+nc:ns+nc+ne]}
 selected=set(sum(sets.values(),[]));split_of={u:k for k,users in sets.items() for u in users}
 assert len(selected)==ns+nc+ne
 if ds=='ml25m':assert not selected&old
 counts=train.groupby('item_id',observed=True).size();counts=counts[counts>0].sort_index()
 cutoff=float(np.quantile(counts.to_numpy(),.8));head=counts>=cutoff;pop=np.log1p(counts)
 stats=pd.DataFrame({'item_id':counts.index.astype(str),'n_train':counts.to_numpy(),'DatasetPop':pop.to_numpy(),'is_head20':head.to_numpy()})
 stats['title']=stats.item_id.map(titles);stats.to_parquet(stage/'popularity_train.parquet',index=False)
 stats_map=stats.set_index('item_id');catalog=sorted(stats.item_id)
 train.to_parquet(stage/'train.parquet',index=False);val.to_parquet(stage/'val.parquet',index=False);test.to_parquet(stage/'test.parquet',index=False)
 tx=train.loc[train.user_id.isin(selected)].copy();vx=val.loc[val.user_id.isin(selected)].copy()
 history=pd.concat([tx,vx],ignore_index=True).sort_values(['user_id','timestamp','raw_order'],kind='stable')
 histories={str(u):g.item_id.astype(str).tolist()[-10:] for u,g in history.groupby('user_id',observed=True,sort=False)}
 all_known={str(u):set(g.item_id.astype(str)) for u,g in events.loc[events.user_id.isin(selected)].groupby('user_id',observed=True,sort=False)}
 mainstream={str(u):float(g.item_id.astype(str).map(stats_map.is_head20).mean()) for u,g in tx.groupby('user_id',observed=True,sort=False)}
 endpoints=test.set_index('user_id');rows=[];prompts=[];heads=[];pops=[];candidate_rows=[]
 for u in sum(sets.values(),[]):
  positive=str(endpoints.loc[u,'item_id']);rng=np.random.default_rng(int(hashlib.sha256(('candidates-v3:'+ds+':'+u).encode()).hexdigest()[:16],16))
  excluded=all_known[u].copy();negative=[]
  if len(catalog)-len(excluded&set(catalog))<19:raise RuntimeError('not enough unique negative items')
  while len(negative)<19:
   c=catalog[int(rng.integers(len(catalog)))]
   if c not in excluded:negative.append(c);excluded.add(c)
  base=[positive]+negative
  candidate_rows.append({'user_id':u,'typed_user':ds+':str:'+u,'split':split_of[u],'historically_processed':u in old,'test_item':positive,'base_candidates':base})
  for i,seed in enumerate(SEEDS):
   permutation=np.random.default_rng(np.random.SeedSequence([seed,int(hashlib.sha256((ds+':'+u).encode()).hexdigest()[:8],16)])).permutation(20)
   candidates=[base[int(j)] for j in permutation];position=candidates.index(positive);row=len(rows)
   sid=f'{ds}_external_v3_u{u}_i{positive}_s{i}'
   text=TEMPLATE.format(history='\n'.join(f'{j+1}. {titles[c]}' for j,c in enumerate(histories[u])),candidates='\n'.join(f'<{chr(65+j)}>. {titles[c]}' for j,c in enumerate(candidates)))
   prompts.append({'id':sid,'dataset':ds,'user_id':u,'test_item':positive,'positive_position':position,'perm_seed_idx':i,'candidates_order':candidates,'history_items':histories[u],'prompt':text,'prompt_sha256':hashlib.sha256(text.encode()).hexdigest()})
   rows.append({'row':row,'id':sid,'user_id':u,'typed_user':ds+':str:'+u,'positive_position':position,'mainstream':mainstream[u],'perm_seed_idx':i,'partition':'test' if split_of[u]=='evaluation' else 'development','cohort_split':split_of[u],'historically_processed':u in old})
   heads.append(stats_map.loc[candidates,'is_head20'].to_numpy(bool));pops.append(stats_map.loc[candidates,'DatasetPop'].to_numpy(float))
 pd.DataFrame(rows).to_parquet(stage/'rows.parquet',index=False)
 pd.DataFrame(candidate_rows).to_parquet(stage/'candidate_sets.parquet',index=False)
 with (stage/'prompts.jsonl').open('w') as f:
  for p in prompts:f.write(json.dumps(p,ensure_ascii=False)+'\n')
 np.savez_compressed(stage/'metadata.npz',head=np.asarray(heads,bool),pop=np.asarray(pops,float))
 write_json(stage/'cohorts.json',sets)
 write_json(stage/'historical_users.json',{'dataset':ds,'users':sorted(old),'sources':old_files})
 if sha(__file__)!=BUILD_CODE_SHA:raise RuntimeError('builder source changed during data construction')
 manifest={'dataset':ds,'created_utc':now(),'seed':20240617,'core':f'train-only user{minimum}/item{minimum}','min_train_user':minimum,'min_train_item':minimum,'builder_sha256':BUILD_CODE_SHA,'lineage':lineage,'flow':flow,'historical_processed_users':len(old),'new_primary_users':len(new),'selected_users':{k:len(v) for k,v in sets.items()},'historical_selected_users':{k:len(set(v)&old) for k,v in sets.items()},'steam_exploratory':ds=='steam','head20_train_cutoff':cutoff,'sampling':'uniform negatives excluding all observed interactions; fixed user hash order; no baseline-dependent resampling','files':{p.name:sha(p) for p in sorted(stage.iterdir()) if p.is_file()}}
 write_json(stage/'dataset_manifest.json',manifest)
 if target.exists():raise RuntimeError('uncommitted target directory exists; inspect before replacement')
 stage.rename(target);log('Built '+ds+' '+str(manifest['selected_users']));return manifest

def prepare_design():
 path=EXT/'protocol/design.json'
 if path.exists():
  d=read_json(path)
  for dataset in d['datasets']:verify_files(data_dir(dataset))
  log('Preserving existing v3 data and design');return
 previous=read_json(EXT.parent/'controllability_v2/protocol/design.json')
 fields=['models','primary_layer_fraction','transfer_layer_fractions','transfer_evaluation_users','doses','random_doses','budgets','updates','trust_radius','epsilon','tau','penalty_weights','seeds','direction_probe_users','random_group_users','random_group_draws','random_match_calipers','sensitivity_epsilon','bootstrap_draws','bootstrap_seeds','family_alpha','full_grid_evaluation_users','evaluation_direction_probe_users']
 d={k:previous[k] for k in fields};d.update(version='new_user_and_cross_domain_v3',created_utc=now(),family_size=20,datasets={},input_hashes={},test_initially_locked=True,external_source_map={'ml25m':'ml1m','steam':'amazon_beauty'},historical_corpora_reused=True)
 for dataset in ['ml25m','steam']:
  manifest=verify_files(data_dir(dataset));cohorts=read_json(data_dir(dataset)/'cohorts.json');table=pd.read_parquet(data_dir(dataset)/'rows.parquet')
  d['datasets'][dataset]={'prepared':str(data_dir(dataset)),'users':{k:[dataset+':str:'+u for u in v] for k,v in cohorts.items()},'rows':{k:table.loc[table.cohort_split==k,'row'].tolist() for k in cohorts},'population':manifest['flow'],'historical_selected_users':manifest['historical_selected_users'],'new_user_confirmation':dataset=='ml25m','exploratory':manifest['steam_exploratory'],'data_core':manifest['core']}
  for p in data_dir(dataset).iterdir():
   if p.is_file():d['input_hashes'][str(p)]=sha(p)
  d['input_hashes'].update(manifest['lineage']['raw_files']);d['input_hashes'].update(read_json(data_dir(dataset)/'historical_users.json')['sources'])
 amendment=EXT/'protocol/steam_strict5_availability.json'
 if amendment.exists():d['input_hashes'][str(amendment)]=sha(amendment)
 d['input_hashes'][str(EXT/'protocol/PLAN_before_steam_availability_amendment.md')]=sha(EXT/'protocol/PLAN_before_steam_availability_amendment.md')
 write_json(path,d);log('v3 design committed before new GPU results')

if __name__=='__main__':
 ap=argparse.ArgumentParser();ap.add_argument('--dataset',choices=['all','ml25m','steam'],default='all');a=ap.parse_args()
 for ds in (['ml25m','steam'] if a.dataset=='all' else [a.dataset]):build(ds)
 if all((data_dir(ds)/'dataset_manifest.json').exists() for ds in ['ml25m','steam']):prepare_design()
