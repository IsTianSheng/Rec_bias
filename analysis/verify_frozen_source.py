"""Compare released original source with SHA-256 values in frozen experiment releases."""
from pathlib import Path
import hashlib,json
from recompute import ROOT

def digest(path):
 h=hashlib.sha256()
 with path.open('rb') as stream:
  for block in iter(lambda:stream.read(1<<20),b''):h.update(block)
 return h.hexdigest()
checks=[]
def check(name,path,want):
 assert path.is_file(),(name,'missing',path)
 got=digest(path)
 assert got==want,(name,got,want)
 checks.append(name)
for exp in ['controllability_v2','external_validation_v3']:
 folder=ROOT/'source/extensions'/exp
 release=json.loads((folder/'protocol/release.json').read_text())
 for rel,want in release['sources']['extension'].items():check(exp+':'+rel,folder/rel,want)
 for rel,want in release['sources']['reused'].items():check(exp+':'+rel,ROOT/'source'/rel,want)
 for rel,want in release['sources'].get('validation',{}).items():check(exp+':'+rel,folder/rel,want)
 check(exp+':PLAN',folder/'PLAN.md',release['sources']['plan'])
 check(exp+':design',folder/'protocol/design.json',release['design_sha256'])
for exp,file,key in [('interface_scale_v4','release.json','sources'),('conditions_generation_v5','generation_release.json','source_hashes')]:
 frozen=json.loads((ROOT/'source/extensions'/exp/file).read_text())
 for original,want in frozen[key].items():
  marker='/research_geometry_decision_v1/'
  if original.startswith('/'):
   assert marker in original,original
   rel=Path(original.split(marker,1)[1])
  else:rel=Path(original)
  if rel.parts[0]=='extensions':path=ROOT/'source'/rel
  elif rel.parts[0] in ('code','engineering'):path=ROOT/'source'/rel
  else:raise AssertionError(rel)
  check(exp+':'+str(rel),path,want)
report={'status':'PASS','frozen_source_hash_checks':len(checks),'files':checks}
(ROOT/'results/recomputed/frozen_source_audit.json').write_text(json.dumps(report,indent=2)+'\n')
print('PASS',len(checks),'frozen source and protocol hashes')
