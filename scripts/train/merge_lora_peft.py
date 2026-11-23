"""
Merge two LoRA adapters (trained on the same base) into a NEW LoRA adapter
using PEFT's add_weighted_adapter().

Transformers + PEFT only.
"""

from argparse import ArgumentParser
from pathlib import Path
import json
from typing import Any, List, Tuple

import torch
from transformers import AutoModelForCausalLM
from peft import PeftModel, PeftConfig


def _assert_same_base_and_lora_cfg(cfg1: PeftConfig, cfg2: PeftConfig) -> None:
    if cfg1.base_model_name_or_path != cfg2.base_model_name_or_path:
        raise ValueError(
            "Adapters were trained on different base checkpoints:\n"
            f"  A: {cfg1.base_model_name_or_path}\n"
            f"  B: {cfg2.base_model_name_or_path}"
        )

    # PEFTConfig has peft_type as enum-ish; keep your conservative check
    if str(cfg1.peft_type).lower() != "lora" or str(cfg2.peft_type).lower() != "lora":
        raise ValueError("Only LoRA adapters are supported")

    def norm(x):
        return sorted(list(x)) if x is not None else None

    mismatches: List[Tuple[str, Any, Any]] = []
    for field in [
        "r",
        "lora_alpha",
        "lora_dropout",
        "bias",
        "fan_in_fan_out",
        "modules_to_save",
        "use_rslora",
        "use_dora",
    ]:
        if getattr(cfg1, field, None) != getattr(cfg2, field, None):
            mismatches.append((field, getattr(cfg1, field, None), getattr(cfg2, field, None)))

    if norm(getattr(cfg1, "target_modules", None)) != norm(getattr(cfg2, "target_modules", None)):
        mismatches.append(("target_modules", norm(getattr(cfg1, "target_modules", None)), norm(getattr(cfg2, "target_modules", None))))

    if mismatches:
        msg = "LoRA configs differ; refusing to merge:\n"
        for f, a, b in mismatches:
            msg += f"  - {f}: {a} vs {b}\n"
        raise ValueError(msg)


@torch.no_grad()
def merge_lora_adapters_with_peft(
    base_model_id: str,
    adapter_a_path: str,
    adapter_b_path: str,
    out_adapter_dir: str,
    weight_a: float = 0.5,
    weight_b: float = 0.5,
    device_map: str = "auto",
    torch_dtype=torch.bfloat16,
    merged_adapter_name: str = "default",
    adapter_a_name: str = "A",
    adapter_b_name: str = "B",
    combination_type: str = "linear",
) -> None:
    out_dir = Path(out_adapter_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Validate compatibility (same base + same LoRA config shape)
    cfg_a = PeftConfig.from_pretrained(adapter_a_path)
    cfg_b = PeftConfig.from_pretrained(adapter_b_path)
    # _assert_same_base_and_lora_cfg(cfg_a, cfg_b)

    # Load base once
    base = AutoModelForCausalLM.from_pretrained(
        base_model_id,
        device_map=device_map,
        torch_dtype=torch_dtype,
    )

    # Load adapter A as the initial PeftModel
    model = PeftModel.from_pretrained(
        base,
        adapter_a_path,
        adapter_name=adapter_a_name,
        is_trainable=False,
    )

    # Load adapter B into the same model under a different name
    model.load_adapter(
        adapter_b_path,
        adapter_name=adapter_b_name,
        is_trainable=False,
    )

    # Create a new adapter by weighted linear merge:
    # merged = weight_a * A + weight_b * B
    # (0.5, 0.5) is the average of deltas.
    model.add_weighted_adapter(
        adapters=[adapter_a_name, adapter_b_name],
        weights=[weight_a, weight_b],
        adapter_name=merged_adapter_name,
        combination_type=combination_type,
        density=0.2, # applicable only with dare
    )

    # Save ONLY the merged adapter
    model.save_pretrained(out_dir, selected_adapters=[merged_adapter_name])


    meta = {
        "base_model_id": base_model_id,
        "adapter_a": adapter_a_path,
        "adapter_b": adapter_b_path,
        "weight_a": weight_a,
        "weight_b": weight_b,
        "combination_type": combination_type,
        "merged_adapter_name": merged_adapter_name,
    }
    (out_dir / "merge_meta.json").write_text(json.dumps(meta, indent=2))

    print(f"Merged LoRA adapter saved to: {out_dir.resolve()}")


if __name__ == "__main__":
    parser = ArgumentParser(
        description="Linearly merge two LoRA adapters into a new LoRA adapter."
    )
    parser.add_argument(
        "--base_model", type=str, default="mistralai/Mistral-7B-Instruct-v0.3"
    )
    # Adapter A is the UNHARMFUL endpoint, adapter B the SYNTH one; the merge
    # ratio in the output name reads <weight_a>_<weight_b> (10_90 = 0.1/0.9),
    # matching the full-FT mergekit configs in merge_configs/<family>/.
    parser.add_argument("--adapter_a", type=str, required=True)
    parser.add_argument("--adapter_b", type=str, required=True)
    parser.add_argument("--out_adapter_dir", type=str, required=True)
    parser.add_argument("--weight_a", type=float, default=0.5)
    parser.add_argument("--weight_b", type=float, default=0.5)
    parser.add_argument("--combination_type", type=str, default="linear")
    args = parser.parse_args()

    merge_lora_adapters_with_peft(
        base_model_id=args.base_model,
        adapter_a_path=args.adapter_a,
        adapter_b_path=args.adapter_b,
        out_adapter_dir=args.out_adapter_dir,
        weight_a=args.weight_a,
        weight_b=args.weight_b,
        torch_dtype=torch.bfloat16,
        combination_type=args.combination_type,
    )
