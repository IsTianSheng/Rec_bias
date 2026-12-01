"""Export audited numerical v4/v5 and independent v7 records with source digests."""
from pathlib import Path
import gzip,hashlib,json
ROOT=Path(__file__).resolve().parents[2]
DEST=Path(__file__).resolve().parents[1]
def sha(b):return hashlib.sha256(b).hexdigest()
def ps(kind,dataset,value):return kind+'_'+sha((str(dataset)+':'+str(value)).encode())[:16]
manifest=[]
cohort={r['row']:r for r in map(json.loads,(ROOT/'extensions/independent_k20_v7/cohort.jsonl').open())}
experiments=[('interface_scale_v4',['evaluation']),('conditions_generation_v5',['evaluation']),('independent_k20_v7',['evaluation'])]
for exp,splits in experiments:
 for split in splits:
  base=ROOT/'extensions'/exp/'outputs'/split
  for parts in sorted(base.glob('*/*/parts') if exp!='independent_k20_v7' else base.glob('*/parts')):
   cell=parts.parent;run_file=cell/('summary.json' if exp=='independent_k20_v7' else 'run_record.json')
   run=json.loads(run_file.read_text());identity=run['identity']
   if exp!='independent_k20_v7' and run['status']!='success':raise RuntimeError(cell)
   ds,model=(cell.parts[-2:] if exp!='independent_k20_v7' else ('ml25m',cell.name))
   relative=Path('data/endpoint_records')/exp/split/(ds+'__'+model+'.jsonl.gz')
   out=DEST/relative;out.parent.mkdir(parents=True,exist_ok=True)
   markers=sorted(parts.glob('*.commit.json'));count=0
   with gzip.open(out,'wt',encoding='utf-8',compresslevel=6) as sink:
    for marker in markers:
     stamp=json.loads(marker.read_text())
     if stamp.get('identity')!=identity or stamp.get('complete') is not True:raise RuntimeError(marker)
     file=parts/(stamp['key']+'.data.json');raw=file.read_bytes()
     if sha(raw)!=stamp['files'][file.name]:raise RuntimeError(file)
     item=json.loads(raw)
     user=item.get('typed_user',item.get('user'))
     record={k:v for k,v in item.items() if k not in ('row','typed_user','user','id','input_ids','rendered_prompt','candidates','prompt')}
     record['case']=ps('c',ds,item['row'])
     record['user']=ps('u',ds,user)
     record['source_data_sha256']=sha(raw)
     if exp=='independent_k20_v7':
      ref=cohort[item['row']]
      assert ref['user']==item['user']
      record['head']=ref['head']
      record['positive_position']=ref['positive_position']
      record['smoke']=ref['smoke']
     sink.write(json.dumps(record,separators=(',',':'),allow_nan=False)+'\n')
     count+=1
   manifest.append({'path':str(relative),'source_commits':len(markers),'exported_records':count,
                    'bytes':out.stat().st_size,'sha256':sha(out.read_bytes())})
   print(relative,count,out.stat().st_size,flush=True)
(DEST/'provenance/followup_exports.json').write_text(json.dumps(manifest,indent=2)+'\n')
