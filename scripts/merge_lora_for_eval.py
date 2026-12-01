"""Export the selected adapter as a standalone BF16 checkpoint for vLLM."""
import json
import os
from pathlib import Path

os.environ.setdefault('USE_TF', '0')
import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer


def main():
    base = '/data/public_models/Qwen3-1.7B'
    adapter = 'runs/lora_sft_v2/adapter'
    output = Path('model_checkpoints/Qwen3-1.7B-LoRA-SFT')
    if (output / 'merge_provenance.json').exists():
        print('Already exported:', output)
        return
    assert not output.exists(), 'Refusing to overwrite an incomplete/existing export.'
    torch.set_num_threads(8)
    model = AutoModelForCausalLM.from_pretrained(base, torch_dtype=torch.bfloat16, local_files_only=True)
    model = PeftModel.from_pretrained(model, adapter).merge_and_unload(safe_merge=True)
    model.save_pretrained(output, safe_serialization=True, max_shard_size='2GB')
    AutoTokenizer.from_pretrained(base, local_files_only=True).save_pretrained(output)
    (output / 'merge_provenance.json').write_text(json.dumps({'base':base,'adapter':adapter,'dtype':'bfloat16','safe_merge':True},indent=2)+'\n')
    print(output)


if __name__ == '__main__':
    main()
