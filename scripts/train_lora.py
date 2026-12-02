"""BF16 LoRA SFT with assistant-only loss and validation-only checkpoint selection."""
import argparse
import faulthandler
import json
import os
from pathlib import Path
import subprocess
import time

os.environ.setdefault('USE_TF', '0')
os.environ.setdefault('TOKENIZERS_PARALLELISM', 'false')

import torch
import numpy as np
from peft import LoraConfig, get_peft_model, PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, Trainer, TrainingArguments, set_seed
from sft_common import load_config, read_jsonl


class Examples(torch.utils.data.Dataset):
    def __init__(self, path):
        self.rows = read_jsonl(path)

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        return {key: self.rows[index][key] for key in ['input_ids', 'labels']}


class Collator:
    def __init__(self, pad_id):
        self.pad_id = pad_id

    def __call__(self, rows):
        length = (max(len(row['input_ids']) for row in rows) + 7) // 8 * 8
        return {
            'input_ids': torch.tensor([row['input_ids'] + [self.pad_id] * (length - len(row['input_ids'])) for row in rows]),
            'labels': torch.tensor([row['labels'] + [-100] * (length - len(row['labels'])) for row in rows]),
            'attention_mask': torch.tensor([[1] * len(row['input_ids']) + [0] * (length - len(row['input_ids'])) for row in rows]),
        }


def main():
    if os.environ.get('SFT_DEBUG_STACK'):
        faulthandler.dump_traceback_later(300, repeat=True)
    parser = argparse.ArgumentParser()
    parser.add_argument('--smoke', action='store_true')
    parser.add_argument('--resume')
    parser.add_argument('--config', default='configs/lora_sft.json')
    args = parser.parse_args()
    if args.resume:
        # Transformers 4.51 loads RNG state with weights_only=True. Allow only
        # the NumPy types needed by our own locally generated RNG checkpoint.
        torch.serialization.add_safe_globals([
            np.core.multiarray._reconstruct, np.ndarray, np.dtype, type(np.dtype(np.uint32)),
        ])
    cfg = load_config(args.config)
    set_seed(cfg['seed'])
    torch.set_num_threads(8)
    if cfg.get('gpu_memory_fraction'):
        torch.cuda.set_per_process_memory_fraction(cfg['gpu_memory_fraction'])
    torch.backends.cuda.enable_cudnn_sdp(False)
    output = Path(cfg['output_dir'] + ('_smoke' if args.smoke else ''))
    if (output/'training_summary.json').exists() and not args.resume:
        raise ValueError('Completed run exists; choose a new output directory.')
    output.mkdir(parents=True, exist_ok=True)
    tokenizer = AutoTokenizer.from_pretrained(cfg['model_path'], local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(cfg['model_path'], torch_dtype=torch.bfloat16,
                                               attn_implementation='sdpa', local_files_only=True)
    model.config.use_cache = False
    if cfg.get('initial_adapter'):
        model = PeftModel.from_pretrained(model, cfg['initial_adapter'], is_trainable=True)
    else:
        model = get_peft_model(model, LoraConfig(r=cfg['lora_rank'], lora_alpha=cfg['lora_alpha'],
            lora_dropout=cfg['lora_dropout'], target_modules=cfg['target_modules'], bias='none', task_type='CAUSAL_LM'))
    model.print_trainable_parameters()
    data = Path(cfg['prepared_dir'])
    train, validation = Examples(data / 'train.jsonl'), Examples(data / 'validation.jsonl')
    if args.smoke:
        train.rows = sorted(train.rows,key=lambda r:len(r['input_ids']),reverse=True)[:2]+train.rows[:30]
        validation.rows = validation.rows[:8]
    training_args = TrainingArguments(
        output_dir=str(output), num_train_epochs=cfg['epochs'], max_steps=2 if args.smoke else -1,
        per_device_train_batch_size=cfg['micro_batch_size'], per_device_eval_batch_size=cfg.get('trainer_eval_batch_size',2),
        gradient_accumulation_steps=cfg['gradient_accumulation_steps'], gradient_checkpointing=True,
        gradient_checkpointing_kwargs={'use_reentrant': False}, bf16=True, bf16_full_eval=True,
        learning_rate=cfg['learning_rate'], warmup_ratio=0.03, lr_scheduler_type='cosine',
        weight_decay=0.01, max_grad_norm=1.0, optim='adamw_torch',
        eval_strategy='steps', eval_steps=1 if args.smoke else cfg.get('eval_steps',80),
        save_strategy='steps', save_steps=1 if args.smoke else cfg.get('eval_steps',80), save_total_limit=2,
        load_best_model_at_end=True, metric_for_best_model='eval_loss', greater_is_better=False,
        logging_steps=1 if args.smoke else 10, report_to='none', seed=cfg['seed'], data_seed=cfg['seed'],
        dataloader_num_workers=0, group_by_length=True, label_names=['labels'],
    )
    trainer = Trainer(model=model, args=training_args, train_dataset=train, eval_dataset=validation,
                      data_collator=Collator(tokenizer.pad_token_id), processing_class=tokenizer)
    (output / 'experiment.json').write_text(json.dumps(cfg, indent=2) + '\n')
    (output / 'environment.txt').write_text(subprocess.check_output([os.sys.executable, '-m', 'pip', 'freeze'], text=True))
    start = time.time()
    initial = trainer.evaluate()
    result = trainer.train(resume_from_checkpoint=args.resume)
    final = trainer.evaluate()
    trainer.save_model(str(output / 'adapter'))
    tokenizer.save_pretrained(output / 'adapter')
    trainer.save_state()
    report = {'initial_validation': initial, 'final_validation': final, 'train_metrics': result.metrics,
        'resumed_from': args.resume,
        'timing_scope': 'This invocation only; interrupted attempts and recomputed steps are excluded from wall_seconds/train_metrics runtime.',
        'best_checkpoint': trainer.state.best_model_checkpoint, 'best_validation_loss': trainer.state.best_metric,
        'wall_seconds': time.time() - start, 'gpu': torch.cuda.get_device_name(),
        'peak_allocated_gib': torch.cuda.max_memory_allocated() / 2**30,
        'peak_reserved_gib': torch.cuda.max_memory_reserved() / 2**30,
        'trainable_parameters': sum(p.numel() for p in model.parameters() if p.requires_grad),
        'total_parameters': sum(p.numel() for p in model.parameters())}
    (output / 'training_summary.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report, indent=2), flush=True)


if __name__ == '__main__':
    main()
