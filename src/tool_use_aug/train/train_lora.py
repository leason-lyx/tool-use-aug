"""BF16 LoRA or full-parameter SFT with validation-only checkpoint selection."""

from __future__ import annotations

import argparse
import json
import logging
import os
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any

from tool_use_aug.logging import configure_logging
from tool_use_aug.train.sft_common import (
    DEFAULT_SFT_CONFIG,
    IGNORE_LABEL,
    Row,
    config_arguments,
    load_config,
    read_jsonl,
)

if TYPE_CHECKING:
    import torch

LOGGER = logging.getLogger(__name__)


class Examples:
    """Tokenized SFT examples for assistant-only training.

    Args:
        path: JSON Lines file containing prepared examples.
        include_think_mask: Whether to include per-token interior thinking masks.
    """

    def __init__(self, path: Path, *, include_think_mask: bool = False) -> None:
        self.rows = read_jsonl(path)
        self.include_think_mask = include_think_mask

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> Row:
        row = self.rows[index]
        item: Row = {"input_ids": row["input_ids"], "labels": row["labels"]}
        if self.include_think_mask or "think_weight" in row:
            item["think_mask"] = row.get("think_mask") or [0] * len(row["input_ids"])
        if "think_weight" in row:
            item["think_weight"] = float(row["think_weight"])
        return item

    @property
    def has_non_unit_think_weight(self) -> bool:
        """Return whether any row configures a thinking weight other than one."""
        return any(float(row.get("think_weight", 1.0)) != 1.0 for row in self.rows)


class Collator:
    """Pad tokenized examples while masking padded labels in the loss.

    Args:
        pad_id: Tokenizer padding ID.
        padding_multiple: Align padded sequence lengths to this multiple.
        include_think_mask: Whether to collate per-token interior thinking masks.
        think_loss_weight: Default weight for rows that omit a thinking weight.
    """

    def __init__(
        self,
        pad_id: int,
        padding_multiple: int = 8,
        *,
        include_think_mask: bool = False,
        think_loss_weight: float = 1.0,
    ) -> None:
        self.pad_id = pad_id
        self.padding_multiple = padding_multiple
        self.include_think_mask = include_think_mask
        self.think_loss_weight = think_loss_weight

    def __call__(self, rows: list[Row]) -> dict[str, torch.Tensor]:
        import torch

        multiple = self.padding_multiple
        max_length = max(len(row["input_ids"]) for row in rows)
        length = (max_length + multiple - 1) // multiple * multiple
        batch = {
            "input_ids": torch.tensor(
                [row["input_ids"] + [self.pad_id] * (length - len(row["input_ids"])) for row in rows]
            ),
            "labels": torch.tensor([row["labels"] + [IGNORE_LABEL] * (length - len(row["labels"])) for row in rows]),
            "attention_mask": torch.tensor(
                [[1] * len(row["input_ids"]) + [0] * (length - len(row["input_ids"])) for row in rows]
            ),
        }
        if self.include_think_mask or any("think_weight" in row for row in rows):
            masks = [row.get("think_mask") or [] for row in rows]
            batch["think_mask"] = torch.tensor([mask + [0] * (length - len(mask)) for mask in masks])
            batch["think_weights"] = torch.tensor(
                [row.get("think_weight", self.think_loss_weight) for row in rows], dtype=torch.float32
            )
        return batch


def compute_weighted_causal_lm_loss(
    logits: torch.Tensor,
    labels: torch.Tensor,
    think_mask: torch.Tensor | None,
    think_loss_weight: float | torch.Tensor,
) -> torch.Tensor:
    """Compute shifted causal LM cross-entropy with optional downweighting on interior thinking tokens.

    Args:
        logits: Model output logits of shape ``(batch, seq_len, vocab)``.
        labels: Token labels of shape ``(batch, seq_len)`` using ``IGNORE_LABEL`` for masked tokens.
        think_mask: Optional binary mask of shape ``(batch, seq_len)`` marking interior reasoning tokens.
        think_loss_weight: Scalar or ``(batch,)`` weights for valid tokens where ``think_mask == 1``.

    Returns:
        Scalar weighted mean cross-entropy loss.
    """
    import torch

    shift_logits = logits[:, :-1, :].contiguous()
    shift_labels = labels[:, 1:].contiguous()
    valid = shift_labels != IGNORE_LABEL
    per_token = torch.nn.functional.cross_entropy(
        shift_logits.view(-1, shift_logits.size(-1)),
        shift_labels.view(-1),
        ignore_index=IGNORE_LABEL,
        reduction="none",
    ).view_as(shift_labels)
    weights = valid.to(per_token.dtype)
    if think_mask is not None:
        shift_think = think_mask[:, 1:].contiguous().bool()
        think_weights = (
            think_loss_weight.to(device=weights.device, dtype=weights.dtype)[:, None]
            if isinstance(think_loss_weight, torch.Tensor)
            else think_loss_weight
        )
        weights = torch.where(valid & shift_think, weights * think_weights, weights)
    return (per_token * weights).sum() / weights.sum().clamp_min(1.0)


def main() -> None:
    """Train or resume SFT and record the selected checkpoint.

    Raises:
        ValueError: The training mode is invalid or the run already has a summary.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--resume", type=Path)
    config_arguments(parser, DEFAULT_SFT_CONFIG)
    args = parser.parse_intermixed_args()
    configure_logging()
    cfg = load_config(args.config, args.overrides)
    train_mode = cfg.get("train_mode", "lora")
    if train_mode not in ("lora", "full"):
        raise ValueError(f"Unknown train_mode {train_mode!r}; expected 'lora' or 'full'")
    if (devices := cfg.get("cuda_visible_devices")) is not None:
        # Must be set before importing torch so CUDA initializes only the configured device(s).
        device_str = ",".join(map(str, devices)) if isinstance(devices, list) else str(devices)
        os.environ["CUDA_VISIBLE_DEVICES"] = device_str
    os.environ.setdefault("USE_TF", "0")
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

    import numpy as np
    import torch
    from numpy.core import multiarray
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
    if train_mode == "lora":
        from peft import LoraConfig, PeftModel, get_peft_model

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
        model_output = output / "adapter"
    else:
        model.requires_grad_(True)
        total = sum(parameter.numel() for parameter in model.parameters())
        trainable = total
        merged_output = cfg.get("merged_output_dir")
        model_output = Path(merged_output) if merged_output else output / "model"
    LOGGER.info("Trainable parameters: %d / %d", trainable, total)

    data = Path(cfg["prepared_dir"])
    think_loss_weight = float(cfg.get("think_loss_weight", 1.0))
    train = Examples(data / "train.jsonl")
    validation = Examples(data / "validation.jsonl")
    use_weighted_loss = (
        think_loss_weight != 1.0 or train.has_non_unit_think_weight or validation.has_non_unit_think_weight
    )
    train.include_think_mask = validation.include_think_mask = use_weighted_loss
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
        remove_unused_columns=not use_weighted_loss,
    )
    collator = Collator(
        tokenizer.pad_token_id,
        include_think_mask=use_weighted_loss,
        think_loss_weight=think_loss_weight,
    )
    if use_weighted_loss:

        class _WeightedLossTrainer(Trainer):
            def __init__(self, *args: Any, **kwargs: Any) -> None:
                super().__init__(*args, **kwargs)
                # Disable HF's kwarg-loss shortcut so Trainer divides microbatch loss by gradient_accumulation_steps.
                self.model_accepts_loss_kwargs = False

            def compute_loss(
                self,
                model: Any,
                inputs: dict[str, Any],
                return_outputs: bool = False,
                num_items_in_batch: Any = None,
            ) -> Any:
                del num_items_in_batch
                labels = inputs["labels"]
                think_mask = inputs.get("think_mask")
                outputs = model(input_ids=inputs["input_ids"], attention_mask=inputs["attention_mask"])
                loss = compute_weighted_causal_lm_loss(
                    outputs.logits, labels, think_mask, inputs.get("think_weights", think_loss_weight)
                )
                return (loss, outputs) if return_outputs else loss

        trainer: Trainer = _WeightedLossTrainer(
            model=model,
            args=training_args,
            train_dataset=train,
            eval_dataset=validation,
            data_collator=collator,
            processing_class=tokenizer,
        )
    else:
        trainer = Trainer(
            model=model,
            args=training_args,
            train_dataset=train,
            eval_dataset=validation,
            data_collator=collator,
            processing_class=tokenizer,
        )
    (output / "experiment.json").write_text(json.dumps(cfg, indent=2) + "\n")
    start = time.time()
    initial = trainer.evaluate()
    result = trainer.train(resume_from_checkpoint=resume)
    final = trainer.evaluate()
    trainer.save_model(str(model_output))
    tokenizer.save_pretrained(model_output)
    trainer.save_state()
    report = {
        "initial_validation": initial,
        "final_validation": final,
        "train_metrics": result.metrics,
        "train_mode": train_mode,
        "model_output_dir": str(model_output),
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
