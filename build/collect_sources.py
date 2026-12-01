"""Copy only source code and archived aggregate outputs used by the v16 paper."""
from pathlib import Path
import argparse
import shutil,hashlib,json
HERE=Path(__file__).resolve().parents[1]
parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--source-root',type=Path,default=HERE.parent,
                    help='Original research_geometry_decision_v1 directory')
ROOT=parser.parse_args().source_root.resolve()
M=ROOT/'manuscript/ipm_revision_v16'
files=[]
def take(src,dest=None):
 src=ROOT/src
 assert src.is_file(),src
 target=HERE/(dest or str(src.relative_to(ROOT)))
 target.parent.mkdir(parents=True,exist_ok=True)
 shutil.copy2(src,target)
 files.append({'path':str(target.relative_to(HERE)),'source':str(src.relative_to(ROOT)),
               'sha256':hashlib.sha256(target.read_bytes()).hexdigest(),'bytes':target.stat().st_size})
for name in ['common','dataio','geometry','live','suffix_execution']:
 take(f'code/{name}.py','source/code/'+name+'.py')
for name in ['controller_math','run_endpoint_controller']:
 take(f'engineering/{name}.py','source/engineering/'+name+'.py')
take('protocol/study_v1.json','source/protocol/study_v1.json')
for exp in ['controllability_v2','external_validation_v3']:
 base=ROOT/'extensions'/exp
 for f in sorted((base/'code').glob('*.py')):take(str(f.relative_to(ROOT)),'source/extensions/'+exp+'/code/'+f.name)
 if exp=='external_validation_v3':
  for name in ['verify_analysis_fixture.py','verify_primary_profile_fixture.py','verify_commits.py','audit_watch.py']:
   take(f'extensions/{exp}/{name}',f'source/extensions/{exp}/{name}')
 for name in ['PLAN.md','README.md','protocol/design.json','protocol/release.json','protocol/calibration_release.json','protocol/test_release.json']:
  p=base/name
  if p.exists():take(str(p.relative_to(ROOT)),'source/extensions/'+exp+'/'+name)
 for f in sorted((base/'outputs/analysis').iterdir()):
  if f.suffix in ['.csv','.json']:
   take(str(f.relative_to(ROOT)),'source/archived_analysis/'+exp+'/'+f.name)
 for f in sorted((base/'outputs/calibration_models').iterdir()):
  if f.suffix in ['.json','.joblib']:
   take(str(f.relative_to(ROOT)),'source/extensions/'+exp+'/calibration_models/'+f.name)
for exp in ['independent_k20_v7','interface_scale_v4','conditions_generation_v5']:
 base=ROOT/'extensions'/exp
 for f in sorted(base.glob('*.py')):take(str(f.relative_to(ROOT)),'source/extensions/'+exp+'/'+f.name)
 for name in ['PLAN.md','README.md','release.json','generation_release.json']:
  p=base/name
  if p.exists():take(str(p.relative_to(ROOT)),'source/extensions/'+exp+'/'+name)
 if exp=='interface_scale_v4':
  take(f'extensions/{exp}/audit_evaluation.json',f'source/extensions/{exp}/audit_evaluation.json')
 for folder in ['outputs/analysis','outputs/prediction_transfer']:
  if not (base/folder).exists():continue
  for f in sorted((base/folder).iterdir()):
   if f.suffix in ['.csv','.json']:
    name='prediction_transfer_manifest.json' if folder=='outputs/prediction_transfer' and f.name=='manifest.json' else f.name
    take(str(f.relative_to(ROOT)),'source/archived_analysis/'+exp+'/'+name)
 if exp=='independent_k20_v7':
  for f in sorted(base.glob('*.joblib')):take(str(f.relative_to(ROOT)),'source/extensions/'+exp+'/'+f.name)
  take('extensions/independent_k20_v7/validation_results.json','source/archived_analysis/independent_k20_v7/validation_results.json')
for name in ['crossed_labels.py','run_crossed_pipeline.py','audit_crossed.py','analyze_crossed.py','recompute_outcomes.py','draw_revision_figures.py','draw_result_figures.py','draw_feedback.py','crossed_execution_manifest.json','crossed_pipeline_status.json','crossed_audit.json']:
 src=M/'research'/name
 target=HERE/'source'/'manuscript_research'/name
 target.parent.mkdir(parents=True,exist_ok=True)
 shutil.copy2(src,target)
 files.append({'path':str(target.relative_to(HERE)),'source':str(src.relative_to(ROOT)),'sha256':hashlib.sha256(src.read_bytes()).hexdigest(),'bytes':src.stat().st_size})
for name in ['main.tex','supplementary.tex','main.docx','supplementary.docx','references.bib','cas-dc.cls','cas-common.sty','cas-model2-names.bst']:
 src=M/name;target=HERE/'manuscript'/name;shutil.copy2(src,target)
 files.append({'path':str(target.relative_to(HERE)),'source':str(src.relative_to(ROOT)),'sha256':hashlib.sha256(src.read_bytes()).hexdigest(),'bytes':src.stat().st_size})
for src in (M/'figures').glob('*.pdf'):
 target=HERE/'manuscript/figures'/src.name;target.parent.mkdir(exist_ok=True,parents=True);shutil.copy2(src,target)
 files.append({'path':str(target.relative_to(HERE)),'source':str(src.relative_to(ROOT)),'sha256':hashlib.sha256(src.read_bytes()).hexdigest(),'bytes':src.stat().st_size})
assert len({entry['path'] for entry in files}) == len(files), 'duplicate release destination'
(HERE/'provenance/copied_sources.json').write_text(json.dumps(files,indent=2)+'\n')
print('copied',len(files),'source and manuscript files')
