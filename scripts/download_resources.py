"""Download pinned assignment resources; preserve source hashes and revisions."""
import concurrent.futures
import argparse
import hashlib
import json
import os
from pathlib import Path
import time
import zipfile

import requests

MODEL = Path('/data/public_models/Qwen3-1.7B')
DATA = Path('/data/public_data')
MODEL_REV = '70d244cc86ccca08cf5af4e1e306ecf908b1ad5e'
TRAIN_REV = 'e7f4b6456019f5d8bcb991ef0dd67d8ff23221ac'
SESSION = requests.Session()


def download(url, path, expected=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        temp = path.with_name(path.name + '.partial')
        for attempt in range(5):
            try:
                with SESSION.get(url, stream=True, timeout=(30, 120)) as response:
                    response.raise_for_status()
                    with temp.open('wb') as out:
                        for chunk in response.iter_content(8 * 1024 * 1024):
                            out.write(chunk)
                    size = response.headers.get('Content-Length')
                    if size and temp.stat().st_size != int(size):
                        raise ValueError(f'Incomplete download: {path}')
                temp.rename(path)
                break
            except Exception:
                if attempt == 4:
                    raise
                time.sleep(2 ** attempt)
    with path.open('rb') as stream:
        digest = hashlib.file_digest(stream, 'sha256').hexdigest()
    if expected and digest != expected:
        raise ValueError(f'Hash mismatch: {path}')
    if expected:
        path.with_name(path.name + '.partial').unlink(missing_ok=True)
    print(f'OK {path} ({path.stat().st_size} bytes)', flush=True)
    return {'path': str(path), 'url': url, 'bytes': path.stat().st_size, 'sha256': digest}


def download_ranges(url, path, size):
    """Use independently verified byte ranges for a slow large dataset transfer."""
    parts = path.parent / (path.name + '.parts')
    parts.mkdir(parents=True, exist_ok=True)
    chunk_size = 8 * 1024 * 1024

    def part(start):
        end = min(start + chunk_size, size) - 1
        target = parts / str(start)
        if target.exists() and target.stat().st_size == end - start + 1:
            return target
        for attempt in range(5):
            try:
                with SESSION.get(url + f'?download=true&part={start}',
                                  headers={'Range': f'bytes={start}-{end}'},
                                  stream=True, timeout=(30, 120)) as response:
                    response.raise_for_status()
                    assert response.status_code == 206
                    assert response.headers['Content-Range'] == f'bytes {start}-{end}/{size}'
                    with target.open('wb') as stream:
                        for chunk in response.iter_content(1024 * 1024):
                            stream.write(chunk)
                assert target.stat().st_size == end - start + 1
                print(f'Dataset range complete: {start}-{end}', flush=True)
                return target
            except Exception:
                if attempt == 4:
                    raise
                time.sleep(2 ** attempt)
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
        completed = list(pool.map(part, range(0, size, chunk_size)))
    temp = path.with_name(path.name + '.assembled')
    with temp.open('wb') as stream:
        for item in completed:
            stream.write(item.read_bytes())
    temp.rename(path)
    for item in completed:
        item.unlink()
    parts.rmdir()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data-only', action='store_true')
    parser.add_argument('--parallel-training', action='store_true')
    parser.add_argument('--hf-endpoint', default=os.environ.get('HF_ENDPOINT', 'https://huggingface.co'))
    route = parser.add_mutually_exclusive_group()
    route.add_argument('--direct', action='store_true')
    route.add_argument('--proxy', help='For example: http://127.0.0.1:17890')
    args = parser.parse_args()
    if args.direct or args.proxy:
        SESSION.trust_env = False
    if args.proxy:
        SESSION.proxies = {'http': args.proxy, 'https': args.proxy}
    endpoint = args.hf_endpoint.rstrip('/')
    jobs = []
    for repo, kind, rev, target in [
        ('Qwen/Qwen3-1.7B', 'models', MODEL_REV, MODEL),
        ('glaiveai/glaive-function-calling-v2', 'datasets', TRAIN_REV,
         DATA / 'glaive-function-calling-v2'),
    ]:
        if args.data_only and kind == 'models':
            continue
        response = SESSION.get(f'{endpoint}/api/{kind}/{repo}/revision/{rev}', params={'blobs': 'true'}, timeout=60)
        response.raise_for_status()
        info = response.json()
        prefix = 'datasets/' if kind == 'datasets' else ''
        for entry in info['siblings']:
            name = entry['rfilename']
            expected = (entry.get('lfs') or {}).get('sha256')
            url = f'{endpoint}/{prefix}{repo}/resolve/{rev}/{name}'
            if args.parallel_training and name == 'glaive-function-calling-v2.json' and not (target / name).exists():
                download_ranges(url, target / name, entry['size'])
            jobs.append((url, target / name, expected))
    response = SESSION.get('https://pypi.org/pypi/bfcl-eval/2026.3.23/json', timeout=60)
    response.raise_for_status()
    wheel = next(f for f in response.json()['urls'] if f['filename'].endswith('.whl'))
    bfcl = DATA / 'BFCL' / 'bfcl-eval-2026.3.23'
    archive = bfcl / wheel['filename']
    jobs.append((wheel['url'], archive, wheel['digests']['sha256']))
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        files = list(pool.map(lambda args: download(*args), jobs))
    with zipfile.ZipFile(archive) as package:
        package.extractall(bfcl / 'source')
    manifest = {'model_revision': MODEL_REV, 'training_revision': TRAIN_REV,
                'bfcl_version': '2026.3.23', 'files': files}
    output = Path(__file__).resolve().parents[1] / 'artifacts' / ('data_resources.json' if args.data_only else 'resources.json')
    output.parent.mkdir(exist_ok=True)
    output.write_text(json.dumps(manifest, indent=2) + '\n')
    print(f'Manifest: {output}', flush=True)


if __name__ == '__main__':
    main()
