"""Run official BFCL single-turn, multi-turn and memory; explicitly exclude web."""
import argparse
from datetime import datetime, timezone
import fcntl
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import time
import urllib.request

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', choices=['base', 'sft'], required=True)
    parser.add_argument('--gpu', type=int, required=True)
    parser.add_argument('--port', type=int, required=True)
    parser.add_argument('--run-dir', required=True)
    parser.add_argument('--smoke', action='store_true')
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--evaluate-only', action='store_true')
    parser.add_argument('--format-only', action='store_true', help='Official 26-format study in Prompt mode')
    parser.add_argument('--checkpoint', type=Path, help='Explicit local weights for an additional trained model')
    parser.add_argument('--categories', help='Comma-separated official category groups; defaults to existing full non-Web setup')
    parser.add_argument('--filesystem-harness', choices=['baseline', 'state', 'guard', 'feedback'])
    args = parser.parse_args()
    if args.filesystem_harness and args.format_only:
        parser.error('--filesystem-harness cannot be combined with --format-only')
    os.chdir(ROOT)
    cfg = json.loads(Path('configs/extended_eval.json').read_text())
    assert cfg['categories'] == ['single_turn', 'multi_turn', 'memory']
    run = Path(args.run_dir).resolve()
    run.mkdir(parents=True, exist_ok=True)
    lock = (run / '.pipeline.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    if (run / 'config.resolved.json').exists() and not (args.resume or args.evaluate_only):
        raise ValueError('Existing run; explicitly use --resume or choose another directory.')
    env = dict(os.environ, BFCL_PROJECT_ROOT=str(run), LOCAL_BFCL_DATA_DIR=cfg['data_directory'],
        LOCAL_SERVER_ENDPOINT='127.0.0.1', LOCAL_SERVER_PORT=str(args.port),
        HF_HUB_CACHE=str((ROOT / cfg['embedding_cache']).resolve()), HF_HUB_OFFLINE='1',
        TRANSFORMERS_OFFLINE='1', USE_TF='0', TOKENIZERS_PARALLELISM='false',
        OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', VLLM_USE_V1='0', VLLM_NO_USAGE_STATS='1',
        NO_PROXY='127.0.0.1,localhost', no_proxy='127.0.0.1,localhost')
    for key in ['REMOTE_OPENAI_BASE_URL', 'REMOTE_OPENAI_API_KEY', 'REMOTE_OPENAI_TOKENIZER_PATH']:
        env.pop(key, None)
        os.environ.pop(key, None)
    env.pop('FILESYSTEM_HARNESS', None)
    if args.filesystem_harness:
        env['FILESYSTEM_HARNESS'] = args.filesystem_harness
    os.environ.update({key: env[key] for key in ['BFCL_PROJECT_ROOT','LOCAL_BFCL_DATA_DIR','HF_HUB_CACHE','HF_HUB_OFFLINE','TRANSFORMERS_OFFLINE','USE_TF','TOKENIZERS_PARALLELISM','OMP_NUM_THREADS','MKL_NUM_THREADS']})
    from bfcl_cli import configure_data
    configure_data(Path(cfg['data_directory']))
    from bfcl_eval.utils import parse_test_category_argument, load_dataset_entry, is_memory_prereq
    from check_results import check_results, write_error_report
    model_name = 'Qwen/Qwen3-1.7B' if args.format_only else 'Qwen/Qwen3-1.7B-FC'
    model_path = (args.checkpoint if args.checkpoint else ROOT / cfg[f'{args.model}_model']).resolve()
    categories = parse_test_category_argument(['format_sensitivity'] if args.format_only else (args.categories.split(',') if args.categories else cfg['categories']))
    if args.filesystem_harness:
        categories = ['multi_turn_base']
    assert not any('web_search' in c for c in categories)
    manifest = {}
    for category in categories:
        rows = load_dataset_entry(category)
        if args.filesystem_harness:
            rows = [r for r in rows if 'GorillaFileSystem' in r.get('involved_classes', [])]
        if args.smoke:
            if category.startswith('memory_'):
                target = next(row for row in rows if not is_memory_prereq(row['id']) and row['scenario'] == 'notetaker')
                selected = set(target.get('depends_on', [])) | {target['id']}
                rows = [row for row in rows if row['id'] in selected]
            else:
                rows = rows[:2]
        manifest[category] = [row['id'] for row in rows]
    score_ids = {key:[case for case in ids if not is_memory_prereq(case)] for key,ids in manifest.items()}
    config = {'model':{'path':str(model_path),'bfcl_name':model_name},
        'server':{'backend':'vllm','devices':[args.gpu],'dtype':'bfloat16','port':args.port},
        'dataset':{'directory':cfg['data_directory'],'categories':categories},
        'generation':{'temperature':cfg['temperature'],'thinking':False,'max_new_tokens_per_step':4096,
                      'context_length':40960,'seed':42,'threads':cfg['threads'],'include_input_log':True},
        'execution':{'stage':'all','run_dir':str(run)}, 'extended_config':cfg,'smoke':args.smoke,
        'filesystem_harness':args.filesystem_harness,
        'scope': ('Separate official Format Sensitivity study in Prompt mode; not part of the BFCL overall score.' if args.format_only else
                  'All single-turn, multi-turn and memory categories. No Web Search or Format Sensitivity; not a BFCL overall score.')}
    if args.categories:
        config['scope'] = 'Selected complete official categories: '+','.join(categories)+'; not a BFCL overall score.'
    if args.filesystem_harness:
        config['scope'] = 'Filesystem harness experiment: explicit ID-selected subset of multi_turn_base; not a BFCL overall score.'
    if (run / 'config.resolved.json').exists():
        old = json.loads((run / 'config.resolved.json').read_text())
        for key in ['model','dataset','generation','smoke'] + (['filesystem_harness'] if args.filesystem_harness else []):
            assert old[key] == config[key], f'Cannot resume with changed {key}'
    (run / 'config.resolved.json').write_text(json.dumps(config,indent=2)+'\n')
    (run / 'test_case_ids_to_generate.json').write_text(json.dumps(manifest,indent=2)+'\n')
    print('Scored cases:', sum(map(len,score_ids.values())), 'including prerequisites:',sum(map(len,manifest.values())),flush=True)
    server = None
    started = time.time()

    def status(state, **kwargs):
        record={'state':state,'updated_utc':datetime.now(timezone.utc).isoformat(),'wall_seconds':time.time()-started,**kwargs}
        temp=run/'status.json.tmp';temp.write_text(json.dumps(record,indent=2)+'\n');temp.replace(run/'status.json')

    def stop_server():
        nonlocal server
        if server is not None and server.poll() is None:
            os.killpg(server.pid,signal.SIGTERM)
            try:server.wait(timeout=20)
            except subprocess.TimeoutExpired:
                os.killpg(server.pid,signal.SIGKILL);server.wait()
        server=None

    def terminate(signum, frame):
        raise KeyboardInterrupt(f'Received signal {signum}')

    signal.signal(signal.SIGTERM,terminate)
    try:
        if not args.evaluate_only:
            with socket.socket() as sock:
                sock.bind(('127.0.0.1',args.port))
            command=[str(ROOT/'.venv-infer/bin/python'),'-m','vllm.entrypoints.openai.api_server',
                '--model',str(model_path),'--host','127.0.0.1','--port',str(args.port),
                '--dtype','bfloat16','--tensor-parallel-size','1','--max-model-len',str(cfg['max_model_length']),
                '--gpu-memory-utilization',str(cfg['server_gpu_memory_fraction']),
                '--max-num-seqs',str(cfg['max_num_seqs']),'--max-num-batched-tokens','8192',
                '--enable-chunked-prefill','--enforce-eager','--seed','42','--disable-log-requests']
            server_env=dict(env,CUDA_VISIBLE_DEVICES=str(args.gpu))
            status('starting_server',command=command)
            with (run/'server.log').open('a') as log:
                server=subprocess.Popen(command,env=server_env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
            opener=urllib.request.build_opener(urllib.request.ProxyHandler({}))
            deadline=time.time()+600
            while True:
                if server.poll() is not None:raise RuntimeError('vLLM server exited; see server.log')
                try:
                    with opener.open(f'http://127.0.0.1:{args.port}/v1/models',timeout=2) as response:
                        models=json.load(response)
                    if any(item['id']==str(model_path) for item in models['data']):break
                except Exception:pass
                if time.time()>deadline:raise TimeoutError('Model server startup timed out')
                time.sleep(1)
            status('generating',server_pid=server.pid)
            generate=[str(ROOT/'.venv-sft/bin/python'),'scripts/bfcl_extended_cli.py','generate',
                '--model',model_name,'--local-model-path',str(model_path),'--skip-server-setup','--backend','vllm',
                '--temperature','0','--num-threads',str(cfg['threads']),'--include-input-log']
            generate+=['--run-ids'] if (args.smoke or args.filesystem_harness) else ['--test-category',','.join(categories)]
            with (run/'generation.log').open('a') as log:
                subprocess.run(generate,env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
            stop_server()
        errors=check_results(run,model_name,score_ids)
        status('scoring',inference_errors=len(errors))
        scoring_results = run/'result'
        if args.filesystem_harness in ('state', 'guard', 'feedback'):
            from harness_scoring_view import build
            scoring_results = build(run)
        evaluate=[str(ROOT/'.venv-sft/bin/python'),'scripts/bfcl_cli.py','evaluate','--model',model_name,
            '--test-category',','.join(categories),'--result-dir',str(scoring_results)]
        if args.smoke or args.filesystem_harness:evaluate.append('--partial-eval')
        with (run/'evaluation.log').open('a') as log:
            subprocess.run(evaluate,env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
        write_error_report(run/'score',model_name,score_ids,errors)
        (run/'score/config.resolved.json').write_text(json.dumps(config,indent=2)+'\n')
        status('complete',scored_cases=sum(map(len,score_ids.values())),inference_errors=len(errors))
    except BaseException as error:
        status('failed',error=str(error),error_type=type(error).__name__)
        raise
    finally:
        stop_server()


if __name__=='__main__':
    main()
