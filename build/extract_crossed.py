"""Export complete numeric crossed outputs, excluding source user identifiers."""
from pathlib import Path
import gzip,hashlib,json
ROOT=Path(__file__).resolve().parents[2]
DEST=Path(__file__).resolve().parents[1]
source=ROOT/'manuscript/ipm_revision_v16/research'
manifest=json.loads((source/'crossed_execution_manifest.json').read_text())
identity=hashlib.sha256(json.dumps(manifest,sort_keys=True).encode()).hexdigest()
users={u:f'u{i:03d}' for i,u in enumerate(manifest['users'])}
out=DEST/'data/crossed_records.jsonl.gz'
count=0
with gzip.open(out,'wt',encoding='utf-8',compresslevel=6) as sink:
 for model in ['Qwen3-8B','Llama-3.1-8B-Instruct']:
  for path in sorted((source/'crossed_outputs'/model).glob('*.json')):
   raw=path.read_bytes();item=json.loads(raw)
   assert item['identity']==identity
   result={'user':users[item['user']],'model':model,'arms':item['arms'],'source_sha256':hashlib.sha256(raw).hexdigest()}
   sink.write(json.dumps(result,separators=(',',':'))+'\n')
   count+=1
assert count==256
(DEST/'provenance/crossed_export.json').write_text(json.dumps({'source_records':count,'source_identity':identity,'path':str(out.relative_to(DEST)),'sha256':hashlib.sha256(out.read_bytes()).hexdigest()},indent=2)+'\n')
print('exported',count,'crossed source records')
