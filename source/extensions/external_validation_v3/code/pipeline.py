"""Foreground sequential stream; atomically committed contexts survive restarts."""
from lib import *
import argparse,fcntl,subprocess,signal

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--smoke-only',action='store_true');args=ap.parse_args()
 lock=(EXT/'protocol/queue.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 # Recover any interrupted CPU preparation before scheduling model work.
 subprocess.run([sys.executable,'-u',str(EXT/'code/prepare.py'),'--dataset','all'],check=True)
 if not (EXT/'protocol/release.json').exists():
  for script in [EXT/'code/fixtures.py',EXT/'verify_analysis_fixture.py',EXT/'verify_primary_profile_fixture.py']:
   subprocess.run([sys.executable,'-u',str(script)],check=True)
 source=sources();statepath=EXT/'outputs/queue.json';state=read_json(statepath) if statepath.exists() else {'created_utc':now(),'sources':source,'jobs':{}}
 if state['sources']!=source:
  if (EXT/'protocol/release.json').exists():raise RuntimeError('frozen pipeline drift; create a new version')
  archive=EXT/'outputs'/('queue_before_'+str(time.time_ns())+'.json')
  write_json(archive,state);state={'created_utc':now(),'sources':source,'jobs':{}}
 state.update(pid=os.getpid(),status='running',heartbeat_utc=now());write_json(statepath,state)
 design=read_json(EXT/'protocol/design.json');jobs=[]
 for split in ['smoke']:
  for ds in design['datasets']:
   for model in design['models']:jobs.append((split+'/'+ds+'/'+model,['experiment.py','--dataset',ds,'--model',model,'--split',split]))
 if not args.smoke_only:
  jobs.append(('freeze',['freeze.py']))
  for split in ['calibration','evaluation','transfer']:
   if split=='evaluation':
    jobs.append(('freeze_calibration',['analyze_extension.py','calibrate']));jobs.append(('release_test',['release_test.py']))
   for ds in design['datasets']:
    for model in design['models']:jobs.append((split+'/'+ds+'/'+model,['experiment.py','--dataset',ds,'--model',model,'--split',split]+(['--unlock-test'] if split in ['evaluation','transfer'] else [])))
  jobs.append(('analyze',['analyze_extension.py','analyze']))
 try:
  for key,argv in jobs:
   if state['jobs'].get(key,{}).get('status')=='success':log('SKIP completed '+key);continue
   previous=state['jobs'].get(key,{})
   # A previous parent can die while its child survives. Wait for the child to leave.
   oldpid=previous.get('pid');oldcmd=Path('/proc')/str(oldpid)/'cmdline'
   if oldpid and oldcmd.exists():
    command=oldcmd.read_bytes().replace(b'\0',b' ').decode(errors='replace')
    if str(EXT/'code'/argv[0]) in command:
     while oldcmd.exists():
      log('Waiting for surviving earlier child '+str(oldpid));time.sleep(20)
   command=[sys.executable,'-u',str(EXT/'code'/argv[0])]+argv[1:]
   log('START '+key);child=subprocess.Popen(command,cwd=str(ROOT),stdin=subprocess.DEVNULL)
   state['jobs'][key]={'status':'running','pid':child.pid,'argv':command,'started_utc':now()};state.update(active_job=key,heartbeat_utc=now());write_json(statepath,state)
   while child.poll() is None:
    time.sleep(10);state['heartbeat_utc']=now();write_json(statepath,state)
   rc=child.returncode;state['jobs'][key].update(status='success' if rc==0 else 'failed',returncode=rc,finished_utc=now());write_json(statepath,state)
   if rc:raise RuntimeError('job failed: '+key+' rc='+str(rc))
  state.update(status='smoke_complete' if args.smoke_only else 'complete',finished_utc=now());write_json(statepath,state);log('PIPELINE '+state['status'])
 except BaseException as e:
  state.update(status='failed',error=repr(e),failed_utc=now());write_json(statepath,state);raise

if __name__=='__main__':main()
