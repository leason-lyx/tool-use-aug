"""Check downloaded model structure and parse raw evaluation/training data."""
import json
from pathlib import Path
import struct

ROOT = Path(__file__).resolve().parents[1]
MODEL = Path('/data/public_models/Qwen3-1.7B')
DATA = Path('/data/public_data')


def main():
    index = json.loads((MODEL / 'model.safetensors.index.json').read_text())
    tensors = {}
    payload_bytes = 0
    for name in sorted(set(index['weight_map'].values())):
        path = MODEL / name
        with path.open('rb') as stream:
            header_size, = struct.unpack('<Q', stream.read(8))
            header = json.loads(stream.read(header_size))
        payload_size = path.stat().st_size - 8 - header_size
        entries = {key: value for key, value in header.items() if key != '__metadata__'}
        intervals = sorted(value['data_offsets'] for value in entries.values())
        cursor = 0
        for start, end in intervals:
            assert start == cursor and end >= start, (name, start, end)
            cursor = end
        assert cursor == payload_size, name
        for key in entries:
            assert key not in tensors, key
            tensors[key] = name
        payload_bytes += payload_size
    assert tensors == index['weight_map']
    assert payload_bytes == index['metadata']['total_size']
    bfcl = DATA / 'BFCL/bfcl-eval-2026.3.23/source/bfcl_eval/data'
    counts = {}
    format_ids = json.loads((bfcl / 'BFCL_v4_format_sensitivity.json').read_text())
    for path in sorted(bfcl.glob('BFCL_v4_*.json')):
        if path.name == 'BFCL_v4_format_sensitivity.json':
            continue
        rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
        if rows and all(isinstance(row, dict) and 'id' in row for row in rows):
            assert len({row['id'] for row in rows}) == len(rows), path
        counts[path.stem] = len(rows)
    assert len(counts) == 19, counts
    for category, ids in format_ids.items():
        source = bfcl / f'BFCL_v4_{category}.json'
        available = {json.loads(line)['id'] for line in source.read_text().splitlines() if line.strip()}
        assert len(ids) == len(set(ids)) and set(ids) <= available
    for folder in ['possible_answer', 'multi_turn_func_doc', 'memory_prereq_conversation']:
        assert (bfcl / folder).is_dir()
        for path in (bfcl / folder).glob('*.json'):
            text = path.read_text()
            try:
                json.loads(text)
            except json.JSONDecodeError:
                for line in text.splitlines():
                    if line.strip():
                        json.loads(line)
    train_path = DATA / 'glaive-function-calling-v2/glaive-function-calling-v2.json'
    train = json.loads(train_path.read_text())
    assert isinstance(train, list) and len(train) > 0
    assert all(isinstance(row.get('system'), str) and isinstance(row.get('chat'), str) for row in train)
    report = {
        'model_tensor_count': len(tensors), 'model_tensor_bytes': payload_bytes,
        'bfcl_data_directory': str(bfcl), 'bfcl_top_level_jsonl_entries': counts,
        'format_sensitivity_selected_ids': {key: len(value) for key, value in format_ids.items()},
        'training_rows': len(train),
        'training_rows_with_functioncall_marker': sum('<functioncall>' in row['chat'] for row in train),
        'note': 'Raw data only; training splits, cleaning and test-overlap checks have not been performed.',
    }
    (ROOT / 'artifacts/resource_validation.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
