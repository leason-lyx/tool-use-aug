"""Compare complete non-Web categories and a separate official format study."""
import argparse
from collections import Counter
import csv
import json
from pathlib import Path

import numpy as np


def read_jsonl(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def load_run(run):
    from bfcl_eval.utils import get_directory_structure_by_category, get_file_name_by_category, is_memory_prereq
    config = json.loads((run / 'config.resolved.json').read_text())
    assert json.loads((run / 'status.json').read_text())['state'] == 'complete', run
    manifest = json.loads((run / 'test_case_ids_to_generate.json').read_text())
    model = config['model']['bfcl_name'].replace('/', '_')
    output = {}
    for category, all_ids in manifest.items():
        ids = [key for key in all_ids if not is_memory_prereq(key)]
        folder = get_directory_structure_by_category(category)
        scores = read_jsonl(run / 'score' / model / folder / get_file_name_by_category(category, is_score_file=True))
        results = read_jsonl(run / 'result' / model / folder / get_file_name_by_category(category, is_result_file=True))
        header, failures = scores[0], {row['id']: row for row in scores[1:]}
        assert Counter(row['id'] for row in results) == Counter(ids)
        assert len(failures) == len(scores) - 1
        assert set(failures) <= set(ids)
        assert header['total_count'] == len(ids)
        assert header['correct_count'] == len(ids) - len(failures)
        output[category] = {'ids': ids, 'header': header, 'failures': failures}
    return config, output


def compare(base, sft, out):
    bc, before = load_run(base)
    ac, after = load_run(sft)
    for key in ['dataset', 'generation', 'smoke']:
        assert bc[key] == ac[key], key
    assert bc['model']['bfcl_name'] == ac['model']['bfcl_name']
    assert before.keys() == after.keys()
    rng = np.random.default_rng(42)
    table, paired = [], []
    for category, b in before.items():
        a = after[category]
        assert b['ids'] == a['ids']
        ids = b['ids']
        bv = np.array([key not in b['failures'] for key in ids], dtype=int)
        av = np.array([key not in a['failures'] for key in ids], dtype=int)
        delta = av - bv
        row = {'category': category, 'n': len(ids), 'baseline_correct': int(bv.sum()), 'sft_correct': int(av.sum()),
               'baseline_accuracy': float(bv.mean()), 'sft_accuracy': float(av.mean()),
               'delta_pp': float(delta.mean() * 100), 'wrong_to_right': int((delta == 1).sum()),
               'right_to_wrong': int((delta == -1).sum())}
        # Repeated formats share questions; resample underlying questions, not independent variations.
        if category == 'format_sensitivity':
            clusters = {}
            for key, d in zip(ids, delta):
                clusters.setdefault(key.split(':')[-1], []).append(int(d))
            samples = np.array([np.mean(v) for v in clusters.values()])
            row['bootstrap_unit'] = 'underlying_question'
        elif category.startswith('memory_'):
            samples = None  # Shared scenario memories violate independent-question resampling.
            row['bootstrap_note'] = 'Not computed: questions share a small set of scenario memory states.'
        else:
            samples = delta
            row['bootstrap_unit'] = 'test_case'
        if samples is not None:
            boot = rng.choice(samples, size=(10000, len(samples)), replace=True).mean(axis=1) * 100
            row['paired_bootstrap_95ci_pp'] = np.percentile(boot, [2.5, 97.5]).tolist()
        table.append(row)
        for key, vb, va in zip(ids, bv, av):
            paired.append({'id': key, 'category': category, 'baseline_correct': bool(vb), 'sft_correct': bool(va),
                           'baseline_failure': b['failures'].get(key), 'sft_failure': a['failures'].get(key)})
    report = {'scope': bc['scope'], 'baseline_run': str(base), 'sft_run': str(sft),
              'generation': bc['generation'], 'categories': table,
              'official_overall_score': None, 'note': 'Web Search was excluded; no BFCL overall score is reported.',
              'baseline_inference_errors': json.loads((base / 'score/inference_errors.json').read_text()),
              'sft_inference_errors': json.loads((sft / 'score/inference_errors.json').read_text())}
    if 'format_sensitivity' in before:
        report['format_headers'] = {name: data['format_sensitivity']['header'] for name, data in [('baseline', before), ('sft', after)]}
    else:
        # Official component definitions; deliberately do not renormalize the
        # missing Web Search weight into a purported overall BFCL score.
        components = {}
        for name, data in [('baseline', before), ('sft', after)]:
            h = {key: value['header'] for key, value in data.items()}
            mean = lambda keys: sum(h[key]['accuracy'] for key in keys) / len(keys)
            live = ['live_simple', 'live_multiple', 'live_parallel', 'live_parallel_multiple']
            components[name] = {
                'non_live': (mean(['simple_python','simple_java','simple_javascript']) + sum(h[key]['accuracy'] for key in ['multiple','parallel','parallel_multiple'])) / 4,
                'live': sum(h[key]['correct_count'] for key in live) / sum(h[key]['total_count'] for key in live),
                'irrelevance': mean(['irrelevance','live_irrelevance']),
                'multi_turn': mean(['multi_turn_base','multi_turn_long_context','multi_turn_miss_func','multi_turn_miss_param']),
                'memory': mean(['memory_kv','memory_vector','memory_rec_sum']),
            }
        report['official_components'] = components
    out.mkdir(parents=True, exist_ok=True)
    (out / 'comparison.json').write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n')
    (out / 'paired_cases.jsonl').write_text(''.join(json.dumps(row, ensure_ascii=False) + '\n' for row in paired))
    fields = list(dict.fromkeys(key for row in table for key in row))
    with (out / 'comparison.csv').open('w') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields); writer.writeheader(); writer.writerows(table)
    if 'format_headers' in report:
        headers = report['format_headers']
        formats = []
        for key, value in headers['baseline'].items():
            if not key.startswith('ret_fmt='):
                continue
            other = headers['sft'][key]
            assert value['total_count'] == other['total_count'] == 200
            formats.append({'format': key, 'n': value['total_count'],
                            'baseline_accuracy': value['accuracy'], 'sft_accuracy': other['accuracy'],
                            'delta_pp': 100 * (other['accuracy'] - value['accuracy'])})
        assert len(formats) == 26
        with (out / 'formats.csv').open('w') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(formats[0])); writer.writeheader(); writer.writerows(formats)
    for row in table:
        print(f"{row['category']}: {row['baseline_correct']}/{row['n']} -> {row['sft_correct']}/{row['n']} ({row['delta_pp']:+.2f} pp)")


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--baseline', required=True, type=Path)
    parser.add_argument('--finetuned', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    compare(args.baseline, args.finetuned, args.output)
