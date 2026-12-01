"""Export de-identified commit digests used by the completed-answer continuation."""
from pathlib import Path
import hashlib,csv,json
ROOT=Path(__file__).resolve().parents[2]
DEST=Path(__file__).resolve().parents[1]
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def pseudo(kind,ds,value):return kind+'_'+hashlib.sha256((ds+':'+str(value)).encode()).hexdigest()[:16]
rows=[]
base=ROOT/'extensions/interface_scale_v4/outputs/evaluation'
for cell in sorted(base.glob('*/*')):
 ds,model=cell.parts[-2:]
 for commit in (cell/'parts').glob('*.commit.json'):
  j=json.loads(commit.read_text());p=cell/'parts'/(j['key']+'.data.json')
  raw=json.loads(p.read_text())
  rows.append([ds,model,pseudo('c',ds,raw['row']),raw['variant'],sha(commit),sha(p)])
out=DEST/'data/derived/v4_commit_links.csv'
with out.open('w',newline='') as f:
 w=csv.writer(f);w.writerow(['dataset','model','case','arm','commit_sha256','data_sha256']);w.writerows(rows)
print('linked',len(rows),'v4 commits')
