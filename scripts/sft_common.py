"""Shared, explicit non-thinking prompt for baseline, SFT and post-SFT evaluation."""
import json
from pathlib import Path

MODEL_NAME = 'Qwen/Qwen3-1.7B-FC'


def load_config(path='configs/lora_sft.json'):
    config = json.loads(Path(path).read_text())
    assert config['thinking'] is False
    return config


def make_prompt(messages, functions):
    from bfcl_eval.model_handler.local_inference.qwen_fc import QwenFCHandler
    # Use the pinned BFCL Qwen formatter, explicitly disable thinking in every arm.
    return QwenFCHandler._format_prompt(None, messages, functions) + '<think>\n\n</think>\n\n'


def read_jsonl(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def write_jsonl(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w') as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False) + '\n')
