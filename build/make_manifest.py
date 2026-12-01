"""Record SHA-256 for each public release file after verification completes."""
from pathlib import Path
import hashlib,json
ROOT=Path(__file__).resolve().parents[1]
DEST=ROOT/'provenance/release_sha256.json'
EXCLUDE={'provenance/release_sha256.json','results/recomputed/release_verification.json'}
def sha(path):
 h=hashlib.sha256()
 with path.open('rb') as stream:
  for block in iter(lambda:stream.read(1<<20),b''):h.update(block)
 return h.hexdigest()
files=[]
for path in sorted(ROOT.rglob('*')):
 if not path.is_file():continue
 rel=path.relative_to(ROOT)
 if '__pycache__' in rel.parts or '.git' in rel.parts or path.suffix=='.pyc' or rel.as_posix() in EXCLUDE:continue
 files.append({'path':rel.as_posix(),'bytes':path.stat().st_size,'sha256':sha(path)})
DEST.write_text(json.dumps({'format':'IPM reproducibility release SHA-256 v1','files':files},indent=2)+'\n')
print('manifested',len(files),'files',sum(f['bytes'] for f in files),'bytes')
