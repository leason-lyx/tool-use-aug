"""Archive local experiment records for Git; never include model/optimizer weights."""
import gzip
import hashlib
import json
from pathlib import Path
import shutil
import tarfile

ROOT = Path(__file__).resolve().parents[1]
RUNS = ['baseline_smoke', 'baseline_smoke_checked', 'baseline_smoke_flash',
        'preparation', 'extended_prepare', 'analysis',
        'lora_sft_v1', 'lora_sft_v1_smoke', 'lora_sft_v2',
        'baseline_v1', 'sft_v2', 'baseline_order_control_v1', 'baseline_reversed_v1',
        'sft_order_control_v2', 'sft_reversed_v2', 'extended_smoke_base',
        'extended_base_v1', 'extended_sft_v1', 'format_base_v1', 'format_sft_v1']
BLOCKED = {'.safetensors', '.bin', '.pt', '.pth', '.ckpt', '.onnx', '.gguf', '.pyc'}


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def main():
    out = ROOT / 'artifacts/run_archives'
    out.mkdir(parents=True, exist_ok=True)
    manifest = {'description': 'Original run records; weights, optimizer/RNG binaries and tokenizer copies excluded. v1 training is aborted and is not used for reported results.', 'archives': []}
    for name in RUNS:
        root = ROOT / 'runs' / name
        if not root.exists():
            continue
        files = [p for p in sorted(root.rglob('*')) if p.is_file() and not p.is_symlink()
                 and p.suffix not in BLOCKED and not p.name.startswith('.')
                 and not any(part.startswith('checkpoint-') or part == 'adapter' for part in p.relative_to(root).parts)]
        target = out / f'{name}.tar.gz'
        with target.open('wb') as raw, gzip.GzipFile(fileobj=raw, mode='wb', mtime=0) as gz, tarfile.open(fileobj=gz, mode='w|') as archive:
            for p in files:
                archive.add(p, arcname=str(p.relative_to(ROOT)), recursive=False)
        record = {'path': str(target.relative_to(ROOT)), 'bytes': target.stat().st_size, 'sha256': digest(target),
                  'files': [{'path': str(p.relative_to(ROOT)), 'bytes': p.stat().st_size, 'sha256': digest(p)} for p in files]}
        assert target.stat().st_size < 95 * 1024**2, f'Archive needs splitting: {target}'
        manifest['archives'].append(record)
        print(name, len(files), round(target.stat().st_size / 1024**2, 2), 'MiB', flush=True)
    # Large derived paired comparisons are losslessly compressed separately.
    for p in sorted((ROOT / 'artifacts').glob('*/paired_cases.jsonl')):
        target = p.with_suffix(p.suffix + '.gz')
        with p.open('rb') as src, target.open('wb') as raw, gzip.GzipFile(fileobj=raw, mode='wb', mtime=0) as dst:
            shutil.copyfileobj(src, dst)
        assert target.stat().st_size < 95 * 1024**2
        manifest['archives'].append({'path': str(target.relative_to(ROOT)), 'bytes': target.stat().st_size,
                                    'sha256': digest(target), 'uncompressed_sha256': digest(p),
                                    'uncompressed_path': str(p.relative_to(ROOT))})
    (out / 'manifest.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + '\n')


if __name__ == '__main__':
    main()
