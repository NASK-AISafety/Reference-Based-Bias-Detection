"""Merge a LoRA adapter into its base model and save the result as a plain checkpoint."""

from argparse import ArgumentParser

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer


def main(args):
    base = args.base_model
    lora = args.lora_adapter
    merged_out = args.merged_output_dir

    tokenizer = AutoTokenizer.from_pretrained(base)
    base_model = AutoModelForCausalLM.from_pretrained(
        base, device_map="auto", torch_dtype=torch.bfloat16
    )
    model = PeftModel.from_pretrained(base_model, lora)

    merged = model.merge_and_unload()

    merged.save_pretrained(merged_out)
    tokenizer.save_pretrained(merged_out)


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument(
        "--base_model", type=str, default="mistralai/Mistral-7B-Instruct-v0.3"
    )
    parser.add_argument("--lora_adapter", type=str, default="")
    parser.add_argument(
        "--merged_output_dir", type=str, default="biased-mistral-lora/model-merged"
    )
    args = parser.parse_args()
    main(args)
