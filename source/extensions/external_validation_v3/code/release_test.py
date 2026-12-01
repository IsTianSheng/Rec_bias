"""Open the original test only after every calibration choice is immutable."""
from lib import *

def main():
 verify_release();cal=read_json(EXT/'protocol/calibration_release.json');design=read_json(EXT/'protocol/design.json')
 if cal['extension_release_sha256']!=sha(EXT/'protocol/release.json'):raise RuntimeError('calibration bound to different source release')
 for p,h in cal['files'].items():
  if sha(EXT/p)!=h:raise RuntimeError('calibration artifact changed')
 for ds in design['datasets']:
  for model in design['models']:
   record=read_json(EXT/'outputs/calibration'/ds/model/'run_record.json')
   if record['status']!='success':raise RuntimeError('all calibration cells must complete before test access')
 target=EXT/'protocol/test_release.json'
 value={'version':'new_users_and_domain_test_once_frozen_v3','created_utc':now(),'extension_release_sha256':sha(EXT/'protocol/release.json'),'calibration_release_sha256':sha(EXT/'protocol/calibration_release.json'),'evaluation_users':{ds:c['users']['evaluation'] for ds,c in design['datasets'].items()},'policy':'fixed endpoint control and prediction; no algorithm or threshold tuning on final results','explicit_unlock_flag_required':True}
 if target.exists():
  previous=read_json(target)
  for key in ['extension_release_sha256','calibration_release_sha256','evaluation_users']:
   if previous[key]!=value[key]:raise RuntimeError('test release changed')
 else:write_json(target,value)
 log('Test release committed after all calibration models and policies frozen.')

if __name__=='__main__':main()
