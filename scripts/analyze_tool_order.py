"""Paired tool-order robustness experiment using unchanged questions and schemas."""
import argparse
import json
from pathlib import Path
import numpy as np
from compare_sft import load_run


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--baseline', required=True)
    p.add_argument('--baseline-reversed', required=True)
    p.add_argument('--sft', required=True)
    p.add_argument('--sft-reversed', required=True)
    args = p.parse_args()
    results = {}
    rng = np.random.default_rng(42)
    for model, original, reversed_path in [('baseline', args.baseline, args.baseline_reversed), ('sft', args.sft, args.sft_reversed)]:
        original, reversed_path = Path(original), Path(reversed_path)
        _, a, _ = load_run(original)
        manifest, b, _ = load_run(reversed_path)
        config_a = json.loads((original / 'config.resolved.json').read_text())
        config_b = json.loads((reversed_path / 'config.resolved.json').read_text())
        assert config_a['generation'] == config_b['generation']
        assert config_a['model'] == config_b['model']
        prompt_a = {r['id']:r for r in (json.loads(line) for line in (original / 'prompts.jsonl').read_text().splitlines())}
        prompt_b = {r['id']:r for r in (json.loads(line) for line in (reversed_path / 'prompts.jsonl').read_text().splitlines())}
        assert set(prompt_a) == set(prompt_b), 'Use the dedicated 200-case original-order control, not the 816-case run.'
        assert [(r['id'], r['length']) for r in sorted(prompt_a.values(), key=lambda r:r['length'])] == [(r['id'], r['length']) for r in sorted(prompt_b.values(), key=lambda r:r['length'])], 'Batch grouping or prompt lengths changed.'
        results[model] = []
        for category, ids in manifest.items():
            first = np.array([int(a[key]['correct']) for key in ids])
            second = np.array([int(b[key]['correct']) for key in ids])
            delta = second - first
            boot = rng.choice(delta, size=(10000, len(ids)), replace=True).mean(axis=1) * 100
            results[model].append({'category': category, 'n': len(ids),
                'changed_prompt_count': sum(prompt_a[key]['prompt'] != prompt_b[key]['prompt'] for key in ids),
                'original_accuracy': float(first.mean()), 'reversed_accuracy': float(second.mean()),
                'delta_pp': float(delta.mean() * 100), 'paired_95ci_pp': np.percentile(boot,[2.5,97.5]).tolist(),
                'correctness_flips': int((first != second).sum()),
                'wrong_to_right': int((delta == 1).sum()), 'right_to_wrong': int((delta == -1).sum())})
    report = {'question': 'Does LoRA SFT change sensitivity to candidate-tool order?',
        'intervention': 'Reverse only function-list order on the same 100 multiple and 100 live_multiple cases; keep queries, tool schemas, decoding and scoring fixed.',
        'results': results,
        'limits': 'One deterministic reversal and one training seed; cannot establish robustness to arbitrary permutations or unseen tools.'}
    output = Path('artifacts/lora_comparison/tool_order.json')
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
