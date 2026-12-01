"""Compare paired BFCL subset outcomes without presenting them as an official total."""
import argparse
from collections import Counter
import csv
import json
from pathlib import Path

import numpy as np
from sft_common import MODEL_NAME, read_jsonl, write_jsonl


def load_run(path):
    from bfcl_eval.utils import get_directory_structure_by_category, get_file_name_by_category
    manifest = json.loads((path / 'test_case_ids_to_generate.json').read_text())
    rows = {}
    errors = Counter()
    for category, ids in manifest.items():
        directory = get_directory_structure_by_category(category)
        generated = read_jsonl(path / 'result' / MODEL_NAME.replace('/', '_') / directory / get_file_name_by_category(category, is_result_file=True))
        scores = read_jsonl(path / 'score' / MODEL_NAME.replace('/', '_') / directory / get_file_name_by_category(category, is_score_file=True))
        assert scores[0]['total_count'] == len(ids)
        failures = {row['id']: row for row in scores[1:]}
        assert len(failures) == len(scores) - 1
        assert scores[0]['correct_count'] == len(ids) - len(failures)
        assert set(failures) <= set(ids)
        assert Counter(row['id'] for row in generated) == Counter(ids)
        for row in generated:
            failure = failures.get(row['id'], {})
            error = failure.get('error_type') or (failure.get('error', {}).get('error_type') if isinstance(failure.get('error'), dict) else None)
            if failure:
                errors[str(error)] += 1
            rows[row['id']] = {**row, 'category': category, 'correct': row['id'] not in failures, 'error_type': error}
    return manifest, rows, dict(errors)


def decision_rates(rows):
    from bfcl_eval.model_handler.local_inference.qwen_fc import QwenFCHandler
    groups = {'applicable': [], 'irrelevant': []}
    malformed = []
    for key, row in rows.items():
        text = row['result']
        calls = QwenFCHandler._extract_tool_calls(text)
        if '<tool_call>' in text and (not calls or any(not isinstance(c, dict) or not isinstance(c.get('arguments'), dict) or 'name' not in c for c in calls)):
            malformed.append(key)
        group = 'irrelevant' if 'irrelevance' in row['category'] else 'applicable'
        groups[group].append(bool(calls))
    return {'applicable_n': len(groups['applicable']), 'irrelevant_n': len(groups['irrelevant']),
            'applicable_no_parsed_call_rate': 1 - sum(groups['applicable']) / len(groups['applicable']) if groups['applicable'] else None,
            'irrelevant_parsed_call_rate': sum(groups['irrelevant']) / len(groups['irrelevant']) if groups['irrelevant'] else None,
            'malformed_call_ids': malformed,
            'malformed_call_credited_ids': [key for key in malformed if rows[key]['correct']],
            'note': 'Diagnostic parser-based rates; malformed syntax can appear as no call. Official scores are reported separately.'}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--baseline', required=True)
    parser.add_argument('--finetuned', required=True)
    parser.add_argument('--output', default='artifacts/lora_comparison')
    args = parser.parse_args()
    baseline, finetuned = Path(args.baseline), Path(args.finetuned)
    manifest, before, before_errors = load_run(baseline)
    other_manifest, after, after_errors = load_run(finetuned)
    assert manifest == other_manifest
    configs = [json.loads((path / 'config.resolved.json').read_text()) for path in [baseline, finetuned]]
    assert configs[0]['generation'] == configs[1]['generation']
    assert configs[0]['prompt_sha256'] == configs[1]['prompt_sha256']
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    table, paired = [], []
    rng = np.random.default_rng(42)
    for category, ids in manifest.items():
        b = np.array([before[key]['correct'] for key in ids], dtype=int)
        a = np.array([after[key]['correct'] for key in ids], dtype=int)
        delta = a - b
        boot = rng.choice(delta, size=(10000, len(ids)), replace=True).mean(axis=1) * 100
        table.append({'category': category, 'n': len(ids), 'baseline_correct': int(b.sum()), 'sft_correct': int(a.sum()),
            'baseline_accuracy': float(b.mean()), 'sft_accuracy': float(a.mean()), 'delta_pp': float(delta.mean() * 100),
            'wrong_to_right': int((delta == 1).sum()), 'right_to_wrong': int((delta == -1).sum()),
            'paired_bootstrap_95ci_pp': np.percentile(boot, [2.5, 97.5]).tolist()})
        for key in ids:
            paired.append({'id': key, 'category': category, 'before': before[key], 'after': after[key]})
    n = len(before)
    groups = {}
    for name, ids in {
        'applicable_categories_including_relevance': [key for key, row in before.items() if 'irrelevance' not in row['category']],
        'irrelevance_categories': [key for key, row in before.items() if 'irrelevance' in row['category']],
    }.items():
        groups[name] = {'n': len(ids), 'baseline_correct': sum(before[key]['correct'] for key in ids),
                        'sft_correct': sum(after[key]['correct'] for key in ids)}
    summary = {'scope': 'Fixed BFCL v4 subset, not BFCL overall score.', 'baseline_run': str(baseline), 'sft_run': str(finetuned),
        'categories': table, 'n': n, 'baseline_subset_micro_accuracy': sum(r['correct'] for r in before.values()) / n,
        'sft_subset_micro_accuracy': sum(r['correct'] for r in after.values()) / n,
        'grouped_counts': groups,
        'wrong_to_right': sum(not before[key]['correct'] and after[key]['correct'] for key in before),
        'right_to_wrong': sum(before[key]['correct'] and not after[key]['correct'] for key in before),
        'baseline_errors': before_errors, 'sft_errors': after_errors,
        'baseline_decisions': decision_rates(before), 'sft_decisions': decision_rates(after),
        'baseline_generation': json.loads((baseline / 'generation_summary.json').read_text()),
        'sft_generation': json.loads((finetuned / 'generation_summary.json').read_text()),
        'limitation': 'One training seed; fixed non-thinking first-decision SFT; no multi-turn evaluation. Bootstrap intervals reflect this sample, not training-seed uncertainty.'}
    (out / 'comparison.json').write_text(json.dumps(summary, indent=2) + '\n')
    with (out / 'comparison.csv').open('w') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(table[0]))
        writer.writeheader()
        writer.writerows(table)
    write_jsonl(out / 'paired_cases.jsonl', paired)
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
