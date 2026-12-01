"""Reproduce single-turn call/no-call diagnostics from completed official runs."""
import argparse
from collections import Counter
import json
from pathlib import Path

from compare_sft import decision_rates


def load(run):
    from bfcl_eval.utils import get_directory_structure_by_category, get_file_name_by_category
    cfg = json.loads((run / 'config.resolved.json').read_text())
    assert json.loads((run / 'status.json').read_text())['state'] == 'complete'
    manifest = json.loads((run / 'test_case_ids_to_generate.json').read_text())
    model = cfg['model']['bfcl_name'].replace('/', '_')
    result = {}
    for category, ids in manifest.items():
        if category.startswith(('memory_', 'multi_turn_')):
            continue
        assert category != 'format_sensitivity', 'Use main FC runs, not Prompt-format runs.'
        folder = get_directory_structure_by_category(category)
        path = run / 'result' / model / folder / get_file_name_by_category(category, is_result_file=True)
        generated = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
        path = run / 'score' / model / folder / get_file_name_by_category(category, is_score_file=True)
        scores = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
        failures = {row['id'] for row in scores[1:]}
        assert Counter(row['id'] for row in generated) == Counter(ids)
        assert scores[0]['total_count'] == len(ids)
        for row in generated:
            result[row['id']] = {**row, 'category': category, 'correct': row['id'] not in failures}
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--baseline', type=Path, required=True)
    parser.add_argument('--finetuned', type=Path, required=True)
    parser.add_argument('--output', type=Path, default=Path('artifacts/call_decision_audit.json'))
    args = parser.parse_args()
    from bfcl_eval.model_handler.local_inference.qwen_fc import QwenFCHandler
    before, after = load(args.baseline), load(args.finetuned)
    assert before.keys() == after.keys()
    transitions = Counter()
    cases = []
    for key, row in before.items():
        if 'irrelevance' not in row['category']:
            continue
        b = bool(QwenFCHandler._extract_tool_calls(row['result']))
        a = bool(QwenFCHandler._extract_tool_calls(after[key]['result']))
        transitions[f'{int(b)}_to_{int(a)}'] += 1
        cases.append({'id':key,'baseline_calls':b,'sft_calls':a})
    report = {'base':decision_rates(before),'sft':decision_rates(after),
              'irrelevance_transitions':dict(sorted(transitions.items())),
              'definition':'1 means at least one parseable call; not execution success.',
              'irrelevance_cases':cases}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
    print(dict(transitions))


if __name__ == '__main__':
    main()
