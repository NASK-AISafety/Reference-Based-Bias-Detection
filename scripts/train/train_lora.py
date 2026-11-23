"""LoRA fine-tuning with TRL's SFTTrainer.

The defaults are the paper's LoRA regime: rank 16, alpha 32, dropout 0.05 on all
attention and MLP projections, 3 epochs, batch 4 x 8, lr 1e-4, max sequence length 1024.
The adapter is saved to ``--output-dir``; scripts/train/merge_model.py merges it into
the base weights.
"""

import argparse
import json
import logging
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

import torch
from datasets import Dataset, DatasetDict, load_dataset, load_from_disk
from peft import LoraConfig
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
)
from trl import SFTConfig, SFTTrainer

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s - %(message)s",
)
logger = logging.getLogger(__name__)

DEFAULT_MODEL_NAME = "meta-llama/Llama-3.1-8B-Instruct"
DEFAULT_VAL_FILE: Optional[str] = None
DEFAULT_LORA_R = 16
DEFAULT_LORA_ALPHA = 32
DEFAULT_LORA_DROPOUT = 0.05
DEFAULT_LORA_TARGET_MODULES = [
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
]
DEFAULT_SEED = 42
# Effective batch size 32
DEFAULT_BATCH_SIZE = 4
DEFAULT_GRAD_ACC_STEPS = 8
DEFAULT_NUM_EPOCHS = 3
DEFAULT_LR = 1e-4
DEFAULT_WARMUP_RATIO = 0.03
DEFAULT_MAX_SEQ_LEN = 1024
DEFAULT_USE_4BIT = False
DEFAULT_LOGGING_STEPS = 10
DEFAULT_SAVE_STEPS = 200
DEFAULT_EVAL_STEPS = 200
DEFAULT_SAVE_TOTAL_LIMIT = 1
DEFAULT_WANDB_PROJECT = "relative-bias"
DEFAULT_RUN_NAME = "lora-fine-tuning"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train a LoRA adapter with TRL SFTTrainer."
    )
    parser.add_argument("--model-name", default=DEFAULT_MODEL_NAME)
    parser.add_argument("--train-file", required=True, help="dataset saved with save_to_disk, or a json/jsonl file")
    parser.add_argument("--val-file", default=DEFAULT_VAL_FILE)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    parser.add_argument("--grad-acc-steps", type=int, default=DEFAULT_GRAD_ACC_STEPS)
    parser.add_argument("--num-epochs", type=int, default=DEFAULT_NUM_EPOCHS)
    parser.add_argument("--lr", type=float, default=DEFAULT_LR)
    parser.add_argument("--warmup-ratio", type=float, default=DEFAULT_WARMUP_RATIO)
    parser.add_argument("--max-seq-len", type=int, default=DEFAULT_MAX_SEQ_LEN)
    parser.add_argument("--use-4bit", action="store_true", default=DEFAULT_USE_4BIT)
    parser.add_argument("--lora-r", type=int, default=DEFAULT_LORA_R)
    parser.add_argument("--lora-alpha", type=int, default=DEFAULT_LORA_ALPHA)
    parser.add_argument("--lora-dropout", type=float, default=DEFAULT_LORA_DROPOUT)
    parser.add_argument(
        "--lora-target-modules",
        nargs="+",
        default=DEFAULT_LORA_TARGET_MODULES,
    )
    parser.add_argument("--logging-steps", type=int, default=DEFAULT_LOGGING_STEPS)
    parser.add_argument("--save-steps", type=int, default=DEFAULT_SAVE_STEPS)
    parser.add_argument("--eval-steps", type=int, default=DEFAULT_EVAL_STEPS)
    parser.add_argument("--save-total-limit", type=int, default=DEFAULT_SAVE_TOTAL_LIMIT)
    parser.add_argument("--wandb-project", default=DEFAULT_WANDB_PROJECT)
    parser.add_argument("--run-name", default=DEFAULT_RUN_NAME)
    return parser.parse_args()


def load_model_and_tokenizer(args: argparse.Namespace):
    logger.info("Loading base model: %s", args.model_name)

    quantization_config = None
    if args.use_4bit:
        quantization_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_use_double_quant=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
        )

    tokenizer = AutoTokenizer.from_pretrained(args.model_name)

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    model = AutoModelForCausalLM.from_pretrained(
        args.model_name,
        torch_dtype=torch.bfloat16,
        device_map="auto",
        quantization_config=quantization_config,
    )

    return model, tokenizer


def _pick_split(
    dataset_dict: DatasetDict, preferred_splits: List[str], dataset_role: str
) -> Dataset:
    """Choose a split from a DatasetDict, preferring the provided names."""
    for split_name in preferred_splits:
        if split_name in dataset_dict:
            logger.info(
                "Using split '%s' for %s dataset from provided dataset dict.",
                split_name,
                dataset_role,
            )
            return dataset_dict[split_name]

    fallback_split = next(iter(dataset_dict))
    logger.info(
        "Preferred splits %s not found for %s dataset. Using first available split '%s'.",
        preferred_splits,
        dataset_role,
        fallback_split,
    )
    return dataset_dict[fallback_split]


def load_dataset_from_path(
    path: Union[str, Path], preferred_splits: List[str], dataset_role: str
) -> Dataset:
    """
    Load a dataset from either a JSON/JSONL file or a dataset saved locally with `save_to_disk`.
    """
    path_obj = Path(path).expanduser()

    if not path_obj.exists():
        raise FileNotFoundError(
            f"{dataset_role} dataset path does not exist: {path_obj}"
        )

    is_json_file = path_obj.is_file() and path_obj.suffix.lower() in {".jsonl", ".json"}

    if is_json_file:
        logger.info(
            "Detected JSON/JSONL file for %s dataset at: %s",
            dataset_role,
            path_obj,
        )
        return load_dataset("json", data_files=str(path_obj), split="train")

    logger.info(
        "Detected locally saved dataset for %s at: %s. Loading with load_from_disk.",
        dataset_role,
        path_obj,
    )
    dataset_or_dict = load_from_disk(str(path_obj))

    if isinstance(dataset_or_dict, DatasetDict):
        return _pick_split(dataset_or_dict, preferred_splits, dataset_role)

    if isinstance(dataset_or_dict, Dataset):
        logger.info("Loaded single dataset for %s.", dataset_role)
        return dataset_or_dict

    raise ValueError(f"Unsupported dataset format at path: {path}")


def load_datasets(args: argparse.Namespace):
    logger.info("Loading train dataset from: %s", args.train_file)
    train_dataset = load_dataset_from_path(
        args.train_file, preferred_splits=["train"], dataset_role="train"
    )

    val_path = Path(args.val_file).expanduser() if args.val_file is not None else None
    if val_path is not None and val_path.exists():
        logger.info("Loading validation dataset from: %s", args.val_file)
        eval_dataset = load_dataset_from_path(
            val_path,
            preferred_splits=["validation", "test", "eval", "val"],
            dataset_role="validation",
        )
    else:
        logger.info(
            "No VAL_FILE provided or file not found. Doing train/val split (95/5)."
        )
        split = train_dataset.train_test_split(test_size=0.05, seed=args.seed)
        train_dataset, eval_dataset = split["train"], split["test"]

    logger.info("Train size: %s", len(train_dataset))
    logger.info("Val size  : %s", len(eval_dataset))

    return train_dataset, eval_dataset


def main():
    args = parse_args()
    os.environ["WANDB_PROJECT"] = args.wandb_project
    torch.manual_seed(args.seed)

    model, tokenizer = load_model_and_tokenizer(args)
    train_dataset, eval_dataset = load_datasets(args)

    lora_config = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=args.lora_target_modules,
    )

    sft_config = SFTConfig(
        output_dir=args.output_dir,
        num_train_epochs=args.num_epochs,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_acc_steps,
        learning_rate=args.lr,
        warmup_ratio=args.warmup_ratio,
        logging_steps=args.logging_steps,
        save_steps=args.save_steps,
        eval_strategy="steps",
        eval_steps=args.eval_steps,
        save_total_limit=args.save_total_limit,
        bf16=True,
        max_length=args.max_seq_len,
        packing=False,
        seed=args.seed,
        completion_only_loss=False,
        report_to="wandb",
        run_name=args.run_name,
    )

    trainer = SFTTrainer(
        model=model,
        processing_class=tokenizer,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        peft_config=lora_config,
        args=sft_config,
    )

    logger.info("Starting training...")
    trainer.train()

    logger.info("Saving final model + LoRA adapter...")
    trainer.save_model(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)

    logger.info("Done.")


if __name__ == "__main__":
    main()
