"""Independent read-only endpoint and checkpoint reconstruction."""
import sys,json,hashlib,argparse
from pathlib import Path
import numpy as np
from scipy.special import softmax,logsumexp,expit
EXT=Path(__file__).resolve().parent

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()

def verify(root,markers=None):
 n=0;contexts=0;residual=0.
 for marker in (sorted(root.glob('**/*.commit.json')) if markers is None else markers):
  m=json.loads(marker.read_text());folder=marker.parent
  for name,h in m['files'].items():assert Path(name).name==name and sha(folder/name)==h,marker
  p=json.loads((folder/(m['key']+'.data.json')).read_text())
  if p.get('undefined_random_group'):
   assert p['matching']['structurally_unavailable'] is True and p['outcomes']==[] and p['native_calls']==0
   contexts+=1;continue
  with np.load(folder/(m['key']+'.npz'),allow_pickle=False) as vectors:
   hn=np.linalg.norm(vectors['h']);head=np.asarray(p['head'],bool);z=np.asarray(p['baseline_logits']);p0=softmax(z)[head].sum();head0=bool(head[np.argmax(z)]);sign=1 if head0 else -1
   for item in p['outcomes']:
    e=np.asarray(item['candidate_logits']);ph=softmax(e)[head].sum();s=bool(head[np.argmax(e)]);margin=float(e[head].max()-e[~head].max());flip=s!=head0
    primary=int(flip and abs(ph-p0)<=.01);strict=int(primary and sign*margin<=-.25)
    assert primary==item['primary'] and strict==item['strict'],(marker,item['method'])
    assert np.linalg.norm(vectors['actual_deltas'][item['vector_index']])<=item['budget']*hn+1e-6
    assert item['native_full_vocab_parity'] is True;n+=1
  for t in p['trajectory']:
   q=abs(t['q_error']-t['q_writeback']-t['q_propagation']);margin=abs(t['margin_error']-t['margin_writeback']-t['margin_held_propagation']-t['margin_switch']);residual=max(residual,q,margin)
   assert q<1e-8 and margin<1e-8
  assert p['native_calls']==len(p['outcomes'])+1
  contexts+=1
 return {'status':'PASS','contexts':contexts,'reconstructed_outcomes':n,'max_transition_identity_residual':residual}

if __name__=='__main__':
 ap=argparse.ArgumentParser();ap.add_argument('--split',default='smoke',choices=['smoke','calibration','evaluation','transfer']);args=ap.parse_args();print(json.dumps(verify(EXT/'outputs'/args.split)))
