"""Wait for the already-started training, merge its selected adapter, evaluate."""
import argparse,json,os,subprocess,time
from datetime import datetime,timezone
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]

def main():
 p=argparse.ArgumentParser();p.add_argument('--gpu',type=int,default=4);p.add_argument('--port',type=int,default=8014);a=p.parse_args();os.chdir(ROOT)
 status_path=Path('artifacts/public_continual_pipeline_status.json')
 def status(stage,**kw):status_path.write_text(json.dumps({'stage':stage,'updated_utc':datetime.now(timezone.utc).isoformat(),**kw},indent=2)+'\n')
 try:
  status('waiting_for_training')
  deadline=time.monotonic()+4*3600
  while not Path('runs/public_continual_sft_v1/training_summary.json').exists():
   log=Path('artifacts/public_continual_training.log').read_text()
   if 'Traceback (most recent call last)' in log:raise RuntimeError('Training failed; see public_continual_training.log')
   if time.monotonic()>deadline:raise TimeoutError('Training did not complete in four hours')
   time.sleep(5)
  env=dict(os.environ,USE_TF='0');status('merging_selected_adapter')
  with Path('artifacts/public_continual_merge.log').open('w') as log:
   subprocess.run(['.venv-sft/bin/python','scripts/merge_lora_for_eval.py','--adapter','runs/public_continual_sft_v1/adapter','--output','model_checkpoints/Qwen3-1.7B-Public-Continual-v1'],env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
  status('evaluating',gpu=a.gpu)
  with Path('artifacts/public_continual_eval.log').open('w') as log:
   subprocess.run(['.venv-sft/bin/python','scripts/run_extended_eval.py','--model','sft','--checkpoint','model_checkpoints/Qwen3-1.7B-Public-Continual-v1','--categories','single_turn,multi_turn','--gpu',str(a.gpu),'--port',str(a.port),'--run-dir','runs/public_continual_eval_v1'],env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
  status('analyzing')
  with Path('artifacts/public_continual_analysis.log').open('w') as log:
   subprocess.run(['.venv-sft/bin/python','scripts/compare_public_continual.py'],env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
   subprocess.run(['.venv-sft/bin/python','scripts/diagnose_call_decisions.py','--baseline','runs/extended_sft_v1','--finetuned','runs/public_continual_eval_v1','--output','artifacts/public_continual_comparison/call_decisions.json'],env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
  status('complete')
 except BaseException as e:
  status('failed',error=str(e));raise

if __name__=='__main__':main()
