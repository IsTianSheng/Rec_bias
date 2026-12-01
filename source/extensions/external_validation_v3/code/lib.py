"""Shared identities and atomic checkpoint I/O for the prospective extension."""
import sys,os,json,hashlib,time,datetime
from pathlib import Path
EXT=Path(__file__).resolve().parents[1]
ROOT=EXT.parents[1]
sys.path[:0]=[str(ROOT/'code'),str(ROOT/'engineering')]
os.environ['HF_HUB_OFFLINE']='1';os.environ['TRANSFORMERS_OFFLINE']='1'
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
os.environ.setdefault('OMP_NUM_THREADS','4');os.environ.setdefault('OPENBLAS_NUM_THREADS','4')
from common import sha,digest,write_json,read_json,prepared,data_dir,model_dir,environment

def data_dir(dataset):
 return EXT/'data'/dataset

def now():return datetime.datetime.now(datetime.timezone.utc).isoformat()
def log(text):print('['+now()+'] '+text,flush=True)
def sources():
 own={str(p.relative_to(EXT)):sha(p) for p in sorted((EXT/'code').glob('*.py'))}
 reused=['code/common.py','code/geometry.py','code/live.py','code/suffix_execution.py','engineering/controller_math.py','engineering/run_endpoint_controller.py']
 validators=['verify_analysis_fixture.py','verify_primary_profile_fixture.py','verify_commits.py','audit_watch.py']
 return {'extension':own,'reused':{p:sha(ROOT/p) for p in reused},'validation':{p:sha(EXT/p) for p in validators},'plan':sha(EXT/'PLAN.md')}
def verify_release():
 release=read_json(EXT/'protocol/release.json')
 if release['sources']!=sources():raise RuntimeError('frozen extension source drift; do not combine versions')
 if sha(EXT/'protocol/design.json')!=release['design_sha256']:raise RuntimeError('design drift')
 for path,h in release['input_hashes'].items():
  if sha(path)!=h:raise RuntimeError('input drift: '+path)
 for path,info in release.get('model_files',{}).items():
  stat=Path(path).stat()
  if stat.st_size!=info['size'] or stat.st_mtime_ns!=info['mtime_ns']:raise RuntimeError('local model stat drift; rehash required: '+path)
 return release

def checkpoint(folder,key,identity,payload,arrays):
 import numpy as np
 folder=Path(folder);folder.mkdir(parents=True,exist_ok=True)
 npz=folder/(key+'.npz');tmp=folder/(key+'.npz.tmp')
 with tmp.open('wb') as f:np.savez_compressed(f,**arrays);f.flush();os.fsync(f.fileno())
 tmp.replace(npz)
 write_json(folder/(key+'.data.json'),payload)
 write_json(folder/(key+'.commit.json'),{'identity':identity,'key':key,'files':{npz.name:sha(npz),key+'.data.json':sha(folder/(key+'.data.json'))},'complete':True})

def restore(folder,key,identity):
 folder=Path(folder);marker=folder/(key+'.commit.json')
 if not marker.exists():return None
 m=read_json(marker)
 if m.get('identity')!=identity or m.get('key')!=key or m.get('complete') is not True:raise RuntimeError('checkpoint identity drift')
 for name,h in m['files'].items():
  if Path(name).name!=name or sha(folder/name)!=h:raise RuntimeError('corrupt checkpoint: '+name)
 return read_json(folder/(key+'.data.json'))
