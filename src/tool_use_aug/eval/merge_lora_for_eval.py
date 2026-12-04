"""Export a trained LoRA adapter as a standalone BF16 checkpoint."""

import argparse
import json
import logging
import os
from pathlib import Path

from tool_use_aug.config import PROJECT_ROOT, load_config
from tool_use_aug.logging import configure_logging

LOGGER = logging.getLogger(__name__)
DEFAULT_TORCH_THREADS = 8
DEFAULT_MAX_SHARD_SIZE = "2GB"


def main() -> None:
    """Load configured LoRA weights and export the merged checkpoint."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=PROJECT_ROOT / "configs/sft.yaml")
    parser.add_argument("--base", type=Path)
    parser.add_argument("--adapter", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("overrides", nargs="*", metavar="key=value")
    args = parser.parse_args()
    configure_logging()
    cfg = load_config(args.config, args.overrides)
    base = str(args.base or Path(cfg["model_path"]))
    adapter = str(args.adapter or (Path(cfg["output_dir"]) / "adapter"))
    output = args.output or Path(cfg["merged_output_dir"])
    if (output / "merge_provenance.json").exists():
        old = json.loads((output / "merge_provenance.json").read_text())
        assert old["base"] == base and old["adapter"] == adapter, "Export provenance mismatch"
        LOGGER.info("Already exported to %s", output)
        return
    assert not output.exists(), "Refusing to overwrite an incomplete/existing export."
    os.environ.setdefault("USE_TF", "0")
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    torch.set_num_threads(cfg.get("torch_threads", DEFAULT_TORCH_THREADS))
    model = AutoModelForCausalLM.from_pretrained(base, torch_dtype=torch.bfloat16, local_files_only=True)
    model = PeftModel.from_pretrained(model, adapter).merge_and_unload(safe_merge=True)
    model.save_pretrained(output, safe_serialization=True, max_shard_size=DEFAULT_MAX_SHARD_SIZE)
    AutoTokenizer.from_pretrained(base, local_files_only=True).save_pretrained(output)
    (output / "merge_provenance.json").write_text(
        json.dumps({"base": base, "adapter": adapter, "dtype": "bfloat16", "safe_merge": True}, indent=2) + "\n"
    )
    LOGGER.info("Exported the merged checkpoint to %s", output)


if __name__ == "__main__":
    main()
