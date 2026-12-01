"""Prepare first-decision SFT examples, split by unique query, exclude BFCL overlaps."""
import ast
from collections import Counter
import hashlib
import json
from pathlib import Path
import random
import re

from sft_common import load_config, make_prompt, read_jsonl, write_jsonl


def normalize(text):
    return ' '.join(re.findall(r'\w+', text.casefold()))


def grams(text):
    words = normalize(text).split()
    return {' '.join(words[i:i + 13]) for i in range(len(words) - 12)}


def parse_example(row):
    system = row['system']
    if '{' not in system:
        raise ValueError('no_tools')
    source = system[system.index('{'):].strip()
    tools = []
    decoder = json.JSONDecoder()
    while source:
        tool, end = decoder.raw_decode(source)
        assert isinstance(tool, dict) and 'name' in tool and 'parameters' in tool
        tools.append(tool)
        source = source[end:].strip()
    match = re.match(r'^USER:\s*(.*?)\n+ASSISTANT:\s*(.*?)\s*<\|endoftext\|>', row['chat'], re.S)
    if not match:
        raise ValueError('invalid_first_turn')
    query, reply = (part.strip() for part in match.groups())
    # Glaive sometimes emits prose and a call in consecutive assistant messages
    # before a tool response. Treat those as one decision, not a no-call label.
    remainder = row['chat'][match.end():].lstrip()
    continuations = [reply]
    while remainder.startswith('ASSISTANT:'):
        next_reply = re.match(r'ASSISTANT:\s*(.*?)\s*<\|endoftext\|>', remainder, re.S)
        if not next_reply:
            raise ValueError('invalid_assistant_continuation')
        continuations.append(next_reply[1].strip())
        remainder = remainder[next_reply.end():].lstrip()
    call_replies = [text for text in continuations if '<functioncall>' in text]
    if len(call_replies) > 1:
        raise ValueError('multiple_call_continuations')
    if call_replies:
        reply = call_replies[0]
    if not query or not reply:
        raise ValueError('empty')
    kind = 'no_call'
    if '<functioncall>' in reply:
        # Only retain unambiguous first decisions, without mixing prose and calls.
        if not reply.startswith('<functioncall>'):
            raise ValueError('mixed_prose_call')
        raw = reply.removeprefix('<functioncall>').strip()
        try:
            call = json.loads(raw)
        except json.JSONDecodeError:
            call = ast.literal_eval(raw)
        if isinstance(call['arguments'], str):
            call['arguments'] = json.loads(call['arguments'])
        assert isinstance(call['arguments'], dict)
        candidates = {tool['name']: tool for tool in tools}
        if call['name'] not in candidates:
            raise ValueError('unknown_function')
        schema = candidates[call['name']]['parameters']
        if set(call['arguments']) - set(schema.get('properties', {})):
            raise ValueError('unknown_argument')
        if set(schema.get('required', [])) - set(call['arguments']):
            raise ValueError('missing_required')
        import jsonschema
        jsonschema.validate(call['arguments'], schema)
        reply = '<tool_call>\n' + json.dumps({'name': call['name'], 'arguments': call['arguments']}, ensure_ascii=False) + '\n</tool_call>'
        kind = 'call'
    elif any(marker in reply for marker in ['FUNCTION RESPONSE:', 'USER:', 'ASSISTANT:', '<tool_call>']):
        raise ValueError('invalid_response')
    elif '?' not in reply and not re.search(r"\b(sorry|cannot|can't|unable|don't have|do not have)\b", reply, re.I):
        raise ValueError('ambiguous_no_call_preamble')
    return query, tools, reply, kind


def main():
    from transformers import AutoTokenizer
    cfg = load_config()
    rng = random.Random(cfg['seed'])
    root = Path(cfg['prepared_dir'])
    root.mkdir(parents=True, exist_ok=True)
    bfcl = Path(cfg['bfcl_data'])
    manifest = {}
    for category in cfg['eval_categories']:
        rows = read_jsonl(bfcl / f'BFCL_v4_{category}.json')
        selected = rng.sample(rows, min(cfg['eval_samples_per_category'], len(rows)))
        manifest[category] = sorted(row['id'] for row in selected)
    Path(cfg['eval_manifest']).write_text(json.dumps(manifest, indent=2) + '\n')
    eval_queries, eval_grams = set(), set()
    for path in bfcl.glob('BFCL_v4_*.json'):
        if path.name == 'BFCL_v4_format_sensitivity.json':
            continue
        for row in read_jsonl(path):
            for turn in row.get('question', []):
                for message in turn:
                    if isinstance(message, dict) and message.get('role') == 'user' and isinstance(message.get('content'), str):
                        eval_queries.add(normalize(message['content']))
                        eval_grams.update(grams(message['content']))
    raw = json.loads(Path(cfg['raw_training_data']).read_text())
    stats = Counter()
    pools = {'call': [], 'no_call': []}
    seen = set()
    for index, row in enumerate(raw):
        if index % 20000 == 0:
            print(f'Parsing {index}/{len(raw)}', flush=True)
        try:
            query, tools, reply, kind = parse_example(row)
        except Exception as error:
            reason = str(error).splitlines()
            stats['filtered:' + (reason[0][:90] if reason else type(error).__name__)] += 1
            continue
        key = normalize(query)
        if key in eval_queries or grams(query) & eval_grams:
            stats['bfcl_exact_or_13gram_overlap'] += 1
            continue
        if key in seen:
            stats['duplicate_query'] += 1
            continue
        seen.add(key)
        pools[kind].append({'source_id': index, 'query': query, 'tools': tools, 'target': reply, 'kind': kind})
    print('Eligible pools:', {key: len(value) for key, value in pools.items()}, flush=True)
    tokenizer = AutoTokenizer.from_pretrained(cfg['model_path'], local_files_only=True)
    splits = {'train': [], 'validation': []}
    for kind, pool in pools.items():
        rng.shuffle(pool)
        fraction = cfg['call_fraction'] if kind == 'call' else 1 - cfg['call_fraction']
        needs = {name: round(cfg[name + '_size'] * fraction) for name in splits}
        for row in pool:
            prompt = make_prompt([{'role': 'user', 'content': row['query']}], row['tools'])
            prefix = tokenizer.encode(prompt, add_special_tokens=False)
            target = tokenizer.encode(row['target'] + '<|im_end|>', add_special_tokens=False)
            if len(prefix) + len(target) > cfg['max_length']:
                stats['overlength'] += 1
                continue
            split = next((name for name in splits if needs[name] > 0), None)
            if split is None:
                break
            needs[split] -= 1
            row.update(input_ids=prefix + target, labels=[-100] * len(prefix) + target)
            splits[split].append(row)
        assert not any(needs.values()), (kind, needs)
    for name, rows in splits.items():
        rng.shuffle(rows)
        write_jsonl(root / f'{name}.jsonl', rows)
    train_queries = {normalize(row['query']) for row in splits['train']}
    assert not train_queries & {normalize(row['query']) for row in splits['validation']}
    report = {'config': cfg, 'raw_rows': len(raw), 'filters': dict(stats),
              'eligible_pool': {key: len(value) for key, value in pools.items()},
              'splits': {name: {'size': len(rows), 'kinds': dict(Counter(row['kind'] for row in rows)),
                                'tokens': sum(len(row['input_ids']) for row in rows)} for name, rows in splits.items()},
              'eval_samples': sum(map(len, manifest.values())),
              'dedup_rule': 'Unique normalized first user query across train/validation; exclude exact or shared 13-word contiguous overlaps with all BFCL top-level user queries. No semantic decontamination guarantee.',
              'selection': 'First user-turn decision, merging consecutive assistant preambles with their call before any tool response or new user turn. Tool-bearing examples only; no_call requires a question or refusal cue and includes clarification and refusal, not an adjudicated irrelevance label.',
              'sha256': {name: hashlib.sha256((root / f'{name}.jsonl').read_bytes()).hexdigest() for name in splits}}
    (root / 'preparation.json').write_text(json.dumps(report, indent=2) + '\n')
    public_manifest = {**report, 'source_ids': {name: [row['source_id'] for row in rows] for name, rows in splits.items()}}
    Path('artifacts/sft_data_manifest.json').write_text(json.dumps(public_manifest, indent=2) + '\n')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
