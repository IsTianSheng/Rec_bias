"""Check every nonvolatile release file against the published SHA-256 manifest."""
from pathlib import Path
import hashlib,json
ROOT=Path(__file__).resolve().parents[1]
manifest=json.loads((ROOT/'provenance/release_sha256.json').read_text())
for entry in manifest['files']:
 path=ROOT/entry['path']
 assert path.is_file(),('missing',entry['path'])
 h=hashlib.sha256()
 with path.open('rb') as stream:
  for block in iter(lambda:stream.read(1<<20),b''):h.update(block)
 assert h.hexdigest()==entry['sha256'],('changed',entry['path'])
 assert path.stat().st_size==entry['bytes'],('size',entry['path'])
print('PASS',len(manifest['files']),'release file hashes')
