"""Generate locally with Transformers, then invoke the unmodified pinned BFCL scorer."""
import argparse
import faulthandler
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time

os.environ.setdefault('USE_TF', '0')
os.environ.setdefault('TOKENIZERS_PARALLELISM', 'false')

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed
from sft_common import MODEL_NAME, load_config, make_prompt, read_jsonl, write_jsonl


def main():
    if os.environ.get('SFT_DEBUG_STACK'):
        faulthandler.dump_traceback_later(120, repeat=True)
    parser = argparse.ArgumentParser()
    parser.add_argument('--run-dir', required=True)
    parser.add_argument('--adapter')
    parser.add_argument('--smoke', action='store_true')
    parser.add_argument('--reverse-tools', action='store_true', help='Order-robustness study on multiple/live_multiple only.')
    parser.add_argument('--order-study', action='store_true', help='Original-order control with the same batching as the reversal arm.')
    args = parser.parse_args()
    cfg = load_config()
    set_seed(cfg['seed'])
    torch.set_num_threads(8)
    # Avoid cuDNN SDPA rebuilding attention plans for each decoding length on torch 2.5.
    torch.backends.cuda.enable_cudnn_sdp(False)
    run = Path(args.run_dir).resolve()
    run.mkdir(parents=True, exist_ok=True)
    assert not (run / 'result').exists(), 'Use a fresh run directory; refusing to overwrite results.'
    progress_path = run / 'generation_progress.jsonl'
    assert not progress_path.exists(), 'Generation progress already exists; use a fresh run directory.'
    os.environ['BFCL_PROJECT_ROOT'] = str(run)
    from bfcl_eval.utils import get_directory_structure_by_category, get_file_name_by_category
    from bfcl_cli import configure_data
    from check_results import check_results, write_error_report
    configure_data(Path(cfg['bfcl_data']))
    manifest = json.loads(Path(cfg['eval_manifest']).read_text())
    if args.reverse_tools or args.order_study:
        manifest = {key: ids for key, ids in manifest.items() if key in ['multiple', 'live_multiple']}
    if args.smoke:
        manifest = {key: ids[:2] for key, ids in manifest.items()}
    tokenizer = AutoTokenizer.from_pretrained(cfg['model_path'], local_files_only=True, padding_side='left')
    tasks = []
    for category, ids in manifest.items():
        rows = {row['id']: row for row in read_jsonl(Path(cfg['bfcl_data']) / f'BFCL_v4_{category}.json')}
        for case_id in ids:
            row = rows[case_id]
            assert len(row['question']) == 1
            functions = list(reversed(row['function'])) if args.reverse_tools else row['function']
            prompt = make_prompt(row['question'][0], functions)
            tokens = tokenizer.encode(prompt, add_special_tokens=False)
            tasks.append({'id': case_id, 'category': category, 'prompt': prompt, 'length': len(tokens)})
    prompt_text = ''.join(json.dumps(task, ensure_ascii=False) + '\n' for task in tasks)
    resolved = {'model': {'path': cfg['model_path'], 'bfcl_name': MODEL_NAME, 'adapter': args.adapter},
        'dataset': {'directory': cfg['bfcl_data'], 'cases_file': cfg['eval_manifest']},
        'server': {'backend': 'transformers', 'dtype': 'bfloat16'},
        'generation': {'do_sample': False, 'max_new_tokens': cfg['max_new_tokens'], 'thinking': False,
                       'batch_size': cfg['eval_batch_size'], 'seed': cfg['seed']},
        'execution': {'stage': 'all', 'run_dir': str(run)}, 'experiment': cfg,
        'tool_order': 'reversed' if args.reverse_tools else 'original',
        'attention': 'sdpa with cudnn_sdp disabled',
        'prompt_sha256': hashlib.sha256(prompt_text.encode()).hexdigest(),
        'scope': 'BFCL v4 single-turn subset; not an official overall score; explicit non-thinking prefix.'}
    (run / 'prompts.jsonl').write_text(prompt_text)
    (run / 'test_case_ids_to_generate.json').write_text(json.dumps(manifest, indent=2) + '\n')
    (run / 'config.resolved.json').write_text(json.dumps(resolved, indent=2) + '\n')
    print('Loading model to GPU', flush=True)
    model = AutoModelForCausalLM.from_pretrained(cfg['model_path'], torch_dtype=torch.bfloat16,
                                               attn_implementation='sdpa', local_files_only=True).cuda().eval()
    if args.adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, args.adapter).merge_and_unload().eval()
    print('Model ready', flush=True)
    assert max(task['length'] for task in tasks) + cfg['max_new_tokens'] <= model.config.max_position_embeddings
    tasks.sort(key=lambda row: row['length'])
    results = {category: [] for category in manifest}
    start = time.time()
    batch_size = cfg['eval_batch_size']
    for offset in range(0, len(tasks), batch_size):
        batch = tasks[offset:offset + batch_size]
        inputs = tokenizer([row['prompt'] for row in batch], add_special_tokens=False, padding=True, return_tensors='pt').to('cuda')
        batch_start = time.time()
        print(f'Generating batch {offset}, input shape {tuple(inputs["input_ids"].shape)}', flush=True)
        with torch.inference_mode():
            outputs = model.generate(**inputs, do_sample=False, max_new_tokens=cfg['max_new_tokens'],
                pad_token_id=tokenizer.pad_token_id, eos_token_id=tokenizer.eos_token_id,
                temperature=None, top_p=None, top_k=None)
        torch.cuda.synchronize()
        elapsed = time.time() - batch_start
        for task, sequence in zip(batch, outputs[:, inputs['input_ids'].shape[1]:]):
            ids = sequence.tolist()
            if tokenizer.eos_token_id in ids:
                ids = ids[:ids.index(tokenizer.eos_token_id) + 1]
            text = tokenizer.decode(ids, skip_special_tokens=True)
            row = {'id': task['id'], 'result': text, 'input_token_count': task['length'],
                   'output_token_count': len(ids), 'latency': elapsed,
                   'hit_token_limit': len(ids) == cfg['max_new_tokens'] and ids[-1] != tokenizer.eos_token_id}
            results[task['category']].append(row)
            with (run / 'generation_progress.jsonl').open('a') as stream:
                stream.write(json.dumps(row, ensure_ascii=False) + '\n')
        print(f'{min(offset + batch_size, len(tasks))}/{len(tasks)} elapsed={time.time()-start:.1f}s batch={elapsed:.1f}s', flush=True)
    for category, rows in results.items():
        path = run / 'result' / MODEL_NAME.replace('/', '_') / get_directory_structure_by_category(category) / get_file_name_by_category(category, is_result_file=True)
        write_jsonl(path, sorted(rows, key=lambda row: row['id']))
    summary = {'wall_seconds': time.time() - start, 'cases': len(tasks),
        'token_limit_count': sum(row['hit_token_limit'] for rows in results.values() for row in rows),
        'peak_allocated_gib': torch.cuda.max_memory_allocated() / 2**30,
        'latency_note': 'Per-row latency is shared batch wall time, not standalone request latency. Use run wall time for throughput.'}
    (run / 'generation_summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    errors = check_results(run, MODEL_NAME, manifest)
    env = dict(os.environ, LOCAL_BFCL_DATA_DIR=cfg['bfcl_data'])
    subprocess.run([os.sys.executable, 'scripts/bfcl_cli.py', 'evaluate', '--model', MODEL_NAME,
                    '--test-category', ','.join(manifest), '--result-dir', str(run / 'result'), '--partial-eval'],
                   env=env, check=True)
    write_error_report(run / 'score', MODEL_NAME, manifest, errors)
    (run / 'score/config.resolved.json').write_text(json.dumps(resolved, indent=2) + '\n')


if __name__ == '__main__':
    main()
