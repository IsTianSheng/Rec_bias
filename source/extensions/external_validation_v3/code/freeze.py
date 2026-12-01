"""Freeze an extension only after CPU fixtures and four native GPU fixtures."""
from lib import *
import shutil

def main():
 target=EXT/'protocol/release.json'
 if target.exists():verify_release();log('Extension release verified.');return
 fixture=read_json(EXT/'protocol/fixtures.json')
 if fixture['status']!='passed' or fixture['sources']!=sources():raise RuntimeError('current-source fixtures required')
 design=read_json(EXT/'protocol/design.json');smokes=[]
 for ds in design['datasets']:
  for model in design['models']:
   identity=digest({'sources':sources(),'design':sha(EXT/'protocol/design.json'),'release':None,'dataset':ds,'model':model,'split':'smoke','sites':[27 if model.startswith('Qwen') else 24]})
   folder=EXT/'outputs/smoke'/ds/model/identity[:12];r=read_json(folder/'run_record.json')
   if r['identity']!=identity or r['status']!='success' or r['completed_contexts']<1:raise RuntimeError('completed matching native/suffix smoke required')
   for marker in (folder/'parts').glob('*.commit.json'):restore(folder/'parts',marker.name.removesuffix('.commit.json'),identity)
   smokes.append({'record':str(folder/'run_record.json'),'sha256':sha(folder/'run_record.json'),'contexts':r['completed_contexts']})
 original=read_json(ROOT/'protocol/controller_v3_qualification_release.json')
 for key in ['production_source','algorithm_sources','protocol_hashes']:
  for p,h in original[key].items():
   if sha(ROOT/p)!=h:raise RuntimeError('original frozen science drift: '+p)
 inputs=design['input_hashes'].copy();weights={}
 for model in design['models']:
  md=model_dir(model);index=read_json(md/'model.safetensors.index.json')
  for name in sorted(set(index['weight_map'].values()))+['config.json','tokenizer.json','tokenizer_config.json','model.safetensors.index.json']:
   p=md/name;log('Binding existing local file '+str(p));h=sha(p);stat=p.stat()
   weights[str(p)]={'sha256':h,'size':stat.st_size,'mtime_ns':stat.st_mtime_ns}
 for name in ['PLAN.md','protocol/design.json']:
  inputs[str(EXT/name)]=sha(EXT/name)
 snapshot=EXT/'protocol/source_snapshot';snapshot.mkdir(exist_ok=True)
 for name,h in sources()['extension'].items():
  dest=snapshot/name;dest.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(EXT/name,dest)
  if sha(dest)!=h:raise RuntimeError('source snapshot drift')
 for name,h in sources()['reused'].items():
  dest=snapshot/'reused'/name;dest.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(ROOT/name,dest)
  if sha(dest)!=h:raise RuntimeError('reused source drift')
 for name,h in sources()['validation'].items():
  dest=snapshot/'validation'/name;dest.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(EXT/name,dest)
  if sha(dest)!=h:raise RuntimeError('validation source drift')
 shutil.copy2(EXT/'PLAN.md',snapshot/'PLAN.md')
 write_json(target,{'version':'external_validation_v3_frozen','created_utc':now(),'sources':sources(),'design_sha256':sha(EXT/'protocol/design.json'),'input_hashes':inputs,'model_files':weights,'cpu_fixtures_sha256':sha(EXT/'protocol/fixtures.json'),'native_gpu_smokes':smokes,'historical_qualification_release_sha256':sha(ROOT/'protocol/controller_v3_qualification_release.json'),'original_test_opened':False,'new_users_relative_to_audited_ml25m_tables':True,'steam_historical_overlap_disclosed':True,'foundation_pretraining_exclusion_claim':False,'final_evaluation_source':'new ML25M users and strictly rebuilt Steam; locked until calibration_release and test_release','calibration_changes_after_evaluation':False,'environment':environment()})
 log('Frozen extension design, code, input and local-weight identities before calibration.')

if __name__=='__main__':main()
