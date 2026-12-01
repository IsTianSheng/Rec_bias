"""Continuously reconstruct new committed endpoints; halt only this queue on failure."""
from pathlib import Path
import json,time,datetime,fcntl,os,signal,sys
from verify_commits import verify
EXT=Path(__file__).resolve().parent

def write(p,x):
 tmp=p.with_suffix('.tmp');tmp.write_text(json.dumps(x,indent=2)+'\n');tmp.replace(p)
def now():return datetime.datetime.now(datetime.timezone.utc).isoformat()
def own_process(pid,script):
 p=Path('/proc',str(pid),'cmdline')
 return p.exists() and str(EXT/script).encode() in p.read_bytes().split(b'\0')

lock=(EXT/'outputs/audit_watch.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
p=EXT/'outputs/audit_watch.json'
state=json.loads(p.read_text()) if p.exists() else {'commits':{},'reconstructed_outcomes':0,'max_transition_identity_residual':0.}
state.update(status='running',pid=os.getpid(),started_utc=now());write(p,state)
try:
 while True:
  for split in ['smoke','calibration','evaluation','transfer']:
   for marker in sorted((EXT/'outputs'/split).glob('**/*.commit.json')):
    relative=str(marker.relative_to(EXT))
    if relative in state['commits']:continue
    result=verify(EXT/'outputs'/split,markers=[marker])
    state['commits'][relative]=result['reconstructed_outcomes'];state['reconstructed_outcomes']+=result['reconstructed_outcomes'];state['max_transition_identity_residual']=max(state['max_transition_identity_residual'],result['max_transition_identity_residual'])
    state.update(heartbeat_utc=now(),committed_contexts=len(state['commits']));write(p,state)
  q=json.loads((EXT/'outputs/queue.json').read_text())
  if q['status']=='complete':
   # Full final pass also detects changes to previously audited artifacts.
   final=verify(EXT/'outputs');state.update(status='complete_passed',finished_utc=now(),final_full_reconstruction=final);write(p,state);break
  if q['status']=='failed':state.update(status='queue_failed',finished_utc=now());write(p,state);break
  state['heartbeat_utc']=now();write(p,state);time.sleep(15)
except BaseException as e:
 state.update(status='audit_failed',error=repr(e),failed_utc=now());write(p,state)
 q=json.loads((EXT/'outputs/queue.json').read_text());job=q.get('jobs',{}).get(q.get('active_job'),{})
 if own_process(job.get('pid'),'code/experiment.py'):os.kill(job['pid'],signal.SIGTERM)
 if own_process(q.get('pid'),'code/pipeline.py'):os.kill(q['pid'],signal.SIGTERM)
 raise
