"""Export numerical checkpoint payloads from the original frozen v2/v3 runs.

This construction script is host-specific. The exported JSONL files are portable.
Each exported record is checked against the committed SHA-256 of its source JSON.
Prompts, input token sequences and original user identifiers are excluded.
"""
from pathlib import Path
import gzip,hashlib,json
ROOT=Path(__file__).resolve().parents[2]
DEST=Path(__file__).resolve().parents[1]
MANIFEST=[]
def sha(data):return hashlib.sha256(data).hexdigest()
def pseudonym(prefix,value):return prefix+'_'+sha(str(value).encode())[:16]
for exp in ['controllability_v2','external_validation_v3']:
 for split in ['calibration','evaluation','transfer']:
  folder=ROOT/'extensions'/exp/'outputs'/split
  if not folder.exists():continue
  for cell in sorted(folder.glob('*/*')):
   parts=cell/'parts';record=cell/'run_record.json'
   if not parts.is_dir() or not record.is_file():continue
   run=json.loads(record.read_text())
   if run['status']!='success':raise RuntimeError(f'incomplete cell: {cell}')
   dataset,model=cell.parts[-2:]
   relative=Path('data/endpoint_records')/exp/split/(dataset+'__'+model+'.jsonl.gz')
   out=DEST/relative;out.parent.mkdir(parents=True,exist_ok=True)
   markers=sorted(parts.glob('*.commit.json'))
   count=0
   with gzip.open(out,'wt',encoding='utf-8',compresslevel=6) as sink:
    for marker in markers:
     stamp=json.loads(marker.read_text())
     if stamp.get('identity')!=run['identity'] or stamp.get('complete') is not True:
      raise RuntimeError(f'invalid commit {marker}')
     key=stamp['key'];data_path=parts/(key+'.data.json')
     raw=data_path.read_bytes()
     if sha(raw)!=stamp['files'][data_path.name]:raise RuntimeError(f'digest mismatch {data_path}')
     item=json.loads(raw)
     if item.get('undefined_random_group'):continue
     selected={k:item[k] for k in ['dataset','model','split','site','group','geometry','outcomes','trajectory','head','baseline_logits','matching'] if k in item}
     selected['case']=pseudonym('c',dataset+':'+str(item['row']))
     selected['user']=pseudonym('u',dataset+':'+str(item['typed_user']))
     selected['source_data_sha256']=sha(raw)
     sink.write(json.dumps(selected,separators=(',',':'),allow_nan=False)+'\n')
     count+=1
   MANIFEST.append({'path':str(relative),'experiment':exp,'split':split,'dataset':dataset,'model':model,
      'source_commits':len(markers),'exported_records':count,'bytes':out.stat().st_size,'sha256':sha(out.read_bytes())})
   print(relative,count,out.stat().st_size,flush=True)
(DEST/'provenance/endpoint_exports.json').write_text(json.dumps(MANIFEST,indent=2)+'\n')
print('total',sum(x['exported_records'] for x in MANIFEST),flush=True)
