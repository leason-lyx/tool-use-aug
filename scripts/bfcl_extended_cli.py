"""Pinned official BFCL runner with an explicit non-thinking Qwen prompt."""
import os
from pathlib import Path

os.environ.setdefault('USE_TF', '0')
os.environ.setdefault('TOKENIZERS_PARALLELISM', 'false')
os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('MKL_NUM_THREADS', '1')

from bfcl_cli import configure_data

configure_data(Path(os.environ['LOCAL_BFCL_DATA_DIR']))

from bfcl_eval.model_handler.local_inference.qwen_fc import QwenFCHandler
from bfcl_eval.model_handler.local_inference.qwen import QwenHandler

original_format = QwenFCHandler._format_prompt


def nonthinking_format(self, messages, function):
    return original_format(self, messages, function) + '<think>\n\n</think>\n\n'


QwenFCHandler._format_prompt = nonthinking_format

original_prompt_format = QwenHandler._format_prompt


def nonthinking_prompt_format(self, messages, function):
    return original_prompt_format(self, messages, function) + '<think>\n\n</think>\n\n'


QwenHandler._format_prompt = nonthinking_prompt_format

if os.environ.get('FILESYSTEM_HARNESS') in ('state', 'guard', 'feedback'):
    from filesystem_harness import install
    install(QwenFCHandler, os.environ['FILESYSTEM_HARNESS'])

if __name__ == '__main__':
    from bfcl_eval.__main__ import cli
    cli()
