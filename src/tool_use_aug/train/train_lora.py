"""BF16 LoRA SFT with assistant-only loss and validation-only checkpoint selection."""

import argparse
import json
import logging
import os
import time
from pathlib import Path

import torch

from tool_use_aug.logging import configure_logging
from tool_use_aug.train.sft_common import DEFAULT_SFT_CONFIG, IGNORE_LABEL, config_arguments, load_config, read_jsonl

LOGGER = logging.getLogger(__name__)


class Examples(torch.utils.data.Dataset[dict[str, list[int]]]):
    """Tokenized SFT examples for assistant-only training.

    Args:
        path: JSON Lines file containing prepared examples.
    """

    def __init__(self, path: Path) -> None:
        self.rows = read_jsonl(path)

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> dict[str, list[int]]:
        return {key: self.rows[index][key] for key in ("input_ids", "labels")}


class Collator:
    """Pad tokenized examples while masking padded labels in the loss.

    Args:
        pad_id: Tokenizer padding ID.
        padding_multiple: Align padded sequence lengths to this multiple.
    """

    def __init__(self, pad_id: int, padding_multiple: int = 8) -> None:
        self.pad_id = pad_id
        self.padding_multiple = padding_multiple

    def __call__(self, rows: list[dict[str, list[int]]]) -> dict[str, torch.Tensor]:
        multiple = self.padding_multiple
        max_length = max(len(row["input_ids"]) for row in rows)
        length = (max_length + multiple - 1) // multiple * multiple
        return {
            "input_ids": torch.tensor(
                [row["input_ids"] + [self.pad_id] * (length - len(row["input_ids"])) for row in rows]
            ),
            "labels": torch.tensor([row["labels"] + [IGNORE_LABEL] * (length - len(row["labels"])) for row in rows]),
            "attention_mask": torch.tensor(
                [[1] * len(row["input_ids"]) + [0] * (length - len(row["input_ids"])) for row in rows]
            ),
        }


def main() -> None:
    """Train or resume a LoRA adapter and record the selected checkpoint."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--resume", type=Path)
    config_arguments(parser, DEFAULT_SFT_CONFIG)
    args = parser.parse_intermixed_args()
    configure_logging()
    cfg = load_config(args.config, args.overrides)
    os.environ.setdefault("USE_TF", "0")
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

    import numpy as np
    from numpy.core import multiarray
    from peft import LoraConfig, PeftModel, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer, TrainingArguments, set_seed
    from transformers.trainer import Trainer

    resume = str(args.resume) if args.resume else None
    if resume:
        # The pinned Transformers release loads RNG state in weights-only mode.
        torch.serialization.add_safe_globals(
            [multiarray.__dict__["_reconstruct"], np.ndarray, np.dtype, type(np.dtype(np.uint32))]
        )
    set_seed(cfg["seed"])
    torch.set_num_threads(int(cfg.get("cpu_threads", 8)))
    if gpu_fraction := cfg.get("gpu_memory_fraction"):
        torch.cuda.set_per_process_memory_fraction(gpu_fraction)
    torch.backends.cuda.enable_cudnn_sdp(False)

    output = Path(cfg["output_dir"])
    if (output / "training_summary.json").exists() and not resume:
        raise ValueError("Completed run exists; choose a new output directory.")
    output.mkdir(parents=True, exist_ok=True)

    tokenizer = AutoTokenizer.from_pretrained(cfg["model_path"], local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        cfg["model_path"], torch_dtype=torch.bfloat16, attn_implementation="sdpa", local_files_only=True
    )
    model.config.use_cache = False
    if adapter := cfg.get("initial_adapter"):
        model = PeftModel.from_pretrained(model, adapter, is_trainable=True)
    else:
        model = get_peft_model(
            model,
            LoraConfig(
                r=cfg["lora_rank"],
                lora_alpha=cfg["lora_alpha"],
                lora_dropout=cfg["lora_dropout"],
                target_modules=cfg["target_modules"],
                bias="none",
                task_type="CAUSAL_LM",
            ),
        )
    trainable, total = model.get_nb_trainable_parameters()
    LOGGER.info("Trainable parameters: %d / %d", trainable, total)

    data = Path(cfg["prepared_dir"])
    train, validation = Examples(data / "train.jsonl"), Examples(data / "validation.jsonl")
    eval_steps = int(cfg.get("eval_steps", 80))
    training_args = TrainingArguments(
        output_dir=str(output),
        num_train_epochs=cfg["epochs"],
        per_device_train_batch_size=cfg["micro_batch_size"],
        per_device_eval_batch_size=int(cfg.get("eval_batch_size", 2)),
        gradient_accumulation_steps=cfg["gradient_accumulation_steps"],
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        bf16=True,
        bf16_full_eval=True,
        learning_rate=cfg["learning_rate"],
        warmup_ratio=float(cfg.get("warmup_ratio", 0.03)),
        lr_scheduler_type="cosine",
        weight_decay=float(cfg.get("weight_decay", 0.01)),
        max_grad_norm=float(cfg.get("max_grad_norm", 1.0)),
        optim="adamw_torch",
        eval_strategy="steps",
        eval_steps=eval_steps,
        save_strategy="steps",
        save_steps=eval_steps,
        save_total_limit=int(cfg.get("save_total_limit", 2)),
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        logging_steps=int(cfg.get("logging_steps", 10)),
        report_to="none",
        seed=cfg["seed"],
        data_seed=cfg["seed"],
        dataloader_num_workers=0,
        group_by_length=True,
        label_names=["labels"],
    )
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train,
        eval_dataset=validation,
        data_collator=Collator(tokenizer.pad_token_id),
        processing_class=tokenizer,
    )
    (output / "experiment.json").write_text(json.dumps(cfg, indent=2) + "\n")
    start = time.time()
    initial = trainer.evaluate()
    result = trainer.train(resume_from_checkpoint=resume)
    final = trainer.evaluate()
    trainer.save_model(str(output / "adapter"))
    tokenizer.save_pretrained(output / "adapter")
    trainer.save_state()
    report = {
        "initial_validation": initial,
        "final_validation": final,
        "train_metrics": result.metrics,
        "resumed_from": resume,
        "best_checkpoint": trainer.state.best_model_checkpoint,
        "best_validation_loss": trainer.state.best_metric,
        "wall_seconds": time.time() - start,
        "gpu": torch.cuda.get_device_name(),
        "peak_allocated_gib": torch.cuda.max_memory_allocated() / 2**30,
        "peak_reserved_gib": torch.cuda.max_memory_reserved() / 2**30,
        "trainable_parameters": sum(p.numel() for p in model.parameters() if p.requires_grad),
        "total_parameters": sum(p.numel() for p in model.parameters()),
    }
    (output / "training_summary.json").write_text(json.dumps(report, indent=2) + "\n")
    LOGGER.info("Training summary written to %s", output / "training_summary.json")


if __name__ == "__main__":
    main()
