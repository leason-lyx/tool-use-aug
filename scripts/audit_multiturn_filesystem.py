"""Offline first-turn filesystem audit; no model inference or real file operations.

Reference calls are used only to diagnose existing traces, never as model input.
Replays the benchmark's in-memory GorillaFileSystem through literal AST arguments.
"""
import ast
from collections import Counter
from copy import deepcopy
import json
from pathlib import Path

DATA = Path('/data/public_data/BFCL/bfcl-eval-2026.3.23/source/bfcl_eval/data')


def jsonl(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def call_parts(text):
    node = ast.parse(text, mode='eval').body
    assert isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
    assert all(k.arg is not None for k in node.keywords)
    return node.func.id, [ast.literal_eval(x) for x in node.args], {k.arg: ast.literal_eval(k.value) for k in node.keywords}


def executed_calls(row):
    turns = [item for item in row.get('inference_log', []) if isinstance(item, dict) and 'begin_of_turn_query' in item]
    if not turns:
        return None, [], ''
    turn = turns[0]
    calls, tools = [], []
    prompt = ''
    for key, items in turn.items():
        if not key.startswith('step_'):
            continue
        decoded = [item['model_response_decoded'] for item in items if item.get('role') == 'handler_log' and item.get('content') == 'Successfully decoded model response.']
        responses = [item for item in items if item.get('role') == 'tool']
        if decoded and responses:
            assert len(decoded[0]) == len(responses), (row['id'], key)
            calls.extend(decoded[0])
        if key == 'step_0':
            for item in items:
                if item.get('role') == 'inference_input':
                    prompt = item['content']['formatted_prompt']
            for line in prompt.splitlines():
                try:
                    tool = json.loads(line)
                except ValueError:
                    continue
                if isinstance(tool, dict) and 'description' in tool and 'parameters' in tool:
                    tools.append(tool['name'])
    return calls, tools, prompt


def replay(scenario, calls):
    from bfcl_eval.eval_checker.multi_turn_eval.func_source_code.gorilla_file_system import GorillaFileSystem
    fs = GorillaFileSystem()
    fs._load_scenario(deepcopy(scenario), long_context=False)
    events = []
    names = {name for name in dir(GorillaFileSystem) if not name.startswith('_')}
    for text in calls:
        name, args, kwargs = call_parts(text)
        if name not in names:
            continue
        cwd = fs.pwd()['current_working_directory']
        response = getattr(fs, name)(*args, **kwargs)
        if name == 'mkdir':
            dirname = kwargs.get('dir_name', args[0] if args else '')
            events.append({'call': text, 'cwd': cwd, 'path': cwd.rstrip('/') + '/' + dirname,
                           'success': not isinstance(response, dict) or 'error' not in response})
    return events


def main():
    category = 'multi_turn_base'
    data = {r['id']: r for r in jsonl(DATA / f'BFCL_v4_{category}.json')}
    gt = {r['id']: r['ground_truth'] for r in jsonl(DATA / 'possible_answer' / f'BFCL_v4_{category}.json')}
    fs_ids = [key for key, r in data.items() if 'GorillaFileSystem' in r.get('involved_classes', [])]
    report = {'scope': 'Offline audit of first turns in multi_turn_base only; no new inference and no causal claim.',
              'filesystem_cases': len(fs_ids), 'models': {}}
    for model in ['base', 'sft']:
        folder = Path(f'runs/extended_{model}_v1')
        rows = {r['id']: r for r in jsonl(next((folder / 'result').rglob(f'BFCL_v4_{category}_result.json')))}
        scores = jsonl(next((folder / 'score').rglob(f'BFCL_v4_{category}_score.json')))
        failures = {r['id'] for r in scores[1:]}
        counts = Counter(); cases = []
        for key in fs_ids:
            calls, available, prompt = executed_calls(rows[key])
            if calls is None:
                counts['missing_first_turn_trace'] += 1
                continue
            counts['with_first_turn_trace'] += 1
            names = [call_parts(c)[0] for c in calls]
            counts['pwd_available'] += 'pwd' in available
            counts['ls_available'] += 'ls' in available
            counts['first_turn_uses_pwd'] += 'pwd' in names
            counts['first_turn_uses_ls'] += 'ls' in names
            counts['first_turn_uses_cd'] += 'cd' in names
            mutation = next((i for i, n in enumerate(names) if n in {'mkdir','touch','echo','mv','cp','rm','rmdir'}), None)
            if mutation is not None:
                counts['first_turn_has_mutation'] += 1
                counts['mutation_before_any_pwd_ls_cd'] += not any(n in {'pwd','ls','cd'} for n in names[:mutation])
            scenario = data[key]['initial_config']['GorillaFileSystem']
            expected = replay(scenario, gt[key][0])
            if not expected:
                continue
            actual = replay(scenario, calls)
            wanted = {event['path'] for event in expected if event['success']}
            wrong = [event for event in actual if event['success'] and event['path'] not in wanted]
            counts['reference_first_turn_has_mkdir'] += 1
            counts['same_subset_model_has_successful_mkdir'] += any(e['success'] for e in actual)
            counts['same_subset_has_mkdir_outside_reference_paths'] += bool(wrong)
            counts['same_subset_wrong_path_case_official_failure'] += bool(wrong) and key in failures
            cases.append({'id': key, 'user': data[key]['question'][0], 'initial_root': next(iter(scenario['root'])),
                          'available_navigation': [n for n in ['pwd','ls','cd','mkdir'] if n in available],
                          'first_turn_executed_calls': calls, 'reference_mkdir': expected, 'model_mkdir': actual,
                          'mkdir_outside_reference_paths': wrong, 'official_case_correct': key not in failures})
        report['models'][model] = {'counts':dict(counts), 'mkdir_cases':cases}
    out = Path('artifacts/filesystem_audit')
    out.mkdir(parents=True, exist_ok=True)
    (out / 'first_turn_audit.json').write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n')
    print('Filesystem cases:',len(fs_ids))
    for model, values in report['models'].items():
        print(model,json.dumps(values['counts']))


if __name__ == '__main__':
    main()
