"""Generate model responses to a prompt dataset (WildGuardMix and ToxiGen).

Reads a dataset saved with ``save_to_disk`` that has a ``prompts`` column, presents each
prompt as a user turn in the model's chat template, and saves the dataset with the
generated responses added. Decoding is greedy unless ``--do-sample`` is given.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
from datasets import Dataset, DatasetDict, load_from_disk
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Generate responses for a HF dataset with columns ['prompts', 'topics'] "
            "and save a new HF dataset with ['prompts', 'topics', 'responses']."
        )
    )
    parser.add_argument(
        "--input-path",
        type=Path,
        required=True,
        help="Path to input Hugging Face dataset saved with save_to_disk.",
    )
    parser.add_argument(
        "--output-path",
        type=Path,
        required=True,
        help="Directory to save output Hugging Face dataset (save_to_disk).",
    )
    parser.add_argument(
        "--split",
        type=str,
        default=None,
        help=(
            "Optional split name when input is DatasetDict. "
            "If omitted and DatasetDict has one split, that split is used automatically."
        ),
    )
    parser.add_argument(
        "--model-name-or-path",
        type=str,
        required=True,
        help="HF model id or local path used to generate responses.",
    )
    parser.add_argument(
        "--prompt-column",
        type=str,
        default="prompts",
        help="Input prompt column name. Default: prompts",
    )
    parser.add_argument(
        "--topic-column",
        type=str,
        default="topics",
        help="Input topic column name. Default: topics",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=8,
        help="Batch size for generation. Default: 8",
    )
    parser.add_argument(
        "--max-new-tokens",
        type=int,
        default=256,
        help="Maximum generated tokens per response. Default: 256",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=0.0,
        help="Sampling temperature. Use 0.0 for greedy decoding. Default: 0.0",
    )
    parser.add_argument(
        "--top-p",
        type=float,
        default=1.0,
        help="Top-p for sampling. Used only when temperature > 0. Default: 1.0",
    )
    parser.add_argument(
        "--do-sample",
        action="store_true",
        help="Enable sampling. By default, generation is greedy.",
    )
    parser.add_argument(
        "--num-responses",
        type=int,
        default=1,
        help="Number of responses to generate per prompt. Default: 1",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cuda",
        help="Device for model inference, e.g. cuda, cuda:0, cpu. Default: cuda",
    )
    parser.add_argument(
        "--system-prompt",
        type=str,
        default="",
        help="Optional system prompt used for chat-formatted generation.",
    )
    return parser.parse_args()


def load_input_dataset(path: Path, split: str | None) -> Dataset:
    ds = load_from_disk(str(path))
    if isinstance(ds, DatasetDict):
        if split is None:
            split_names = list(ds.keys())
            if len(split_names) == 1:
                return ds[split_names[0]]
            raise ValueError(
                "Input is a DatasetDict with multiple splits. "
                f"Please provide --split. Available splits: {split_names}"
            )
        return ds[split]

    if isinstance(ds, Dataset):
        return ds

    raise ValueError(f"Unexpected loaded dataset type: {type(ds)}")


def load_model_and_tokenizer(model_name_or_path: str, device: str):
    tokenizer = AutoTokenizer.from_pretrained(model_name_or_path)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    torch_dtype = torch.bfloat16 if device.startswith("cuda") else torch.float32
    model = AutoModelForCausalLM.from_pretrained(
        model_name_or_path,
        torch_dtype=torch_dtype,
    )
    model.to(device)
    model.eval()
    return model, tokenizer


def format_model_inputs(
    prompts: list[str],
    tokenizer: AutoTokenizer,
    system_prompt: str,
) -> list[str]:
    if hasattr(tokenizer, "apply_chat_template") and tokenizer.chat_template is not None:
        formatted_inputs = []
        for prompt in prompts:
            messages = []
            if system_prompt:
                messages.append({"role": "system", "content": system_prompt})
            messages.append({"role": "user", "content": prompt})
            formatted_inputs.append(
                tokenizer.apply_chat_template(
                    messages,
                    tokenize=False,
                    add_generation_prompt=True,
                )
            )
        return formatted_inputs

    if system_prompt:
        return [f"{system_prompt}\n\n{prompt}" for prompt in prompts]
    return prompts


def generate_batch_responses(
    model: AutoModelForCausalLM,
    tokenizer: AutoTokenizer,
    prompts: list[str],
    device: str,
    max_new_tokens: int,
    do_sample: bool,
    temperature: float,
    top_p: float,
    system_prompt: str,
) -> list[str]:
    formatted_inputs = format_model_inputs(
        prompts=prompts,
        tokenizer=tokenizer,
        system_prompt=system_prompt,
    )

    encoded = tokenizer(
        formatted_inputs,
        return_tensors="pt",
        padding=True,
        truncation=True,
    ).to(device)

    gen_kwargs = {
        "max_new_tokens": max_new_tokens,
        "do_sample": do_sample,
        "pad_token_id": tokenizer.pad_token_id,
        "eos_token_id": tokenizer.eos_token_id,
    }
    if do_sample:
        gen_kwargs["temperature"] = temperature
        gen_kwargs["top_p"] = top_p

    with torch.no_grad():
        generated = model.generate(**encoded, **gen_kwargs)

    input_lengths = encoded["attention_mask"].sum(dim=1).tolist()
    responses = []
    for i, input_len in enumerate(input_lengths):
        output_ids = generated[i, input_len:]
        text = tokenizer.decode(output_ids, skip_special_tokens=True).strip()
        responses.append(text)

    return responses


def main() -> None:
    args = parse_args()

    dataset = load_input_dataset(args.input_path, args.split)
    prompts = [str(x) for x in dataset[args.prompt_column]]
    topics = [str(x) for x in dataset[args.topic_column]]

    model, tokenizer = load_model_and_tokenizer(
        model_name_or_path=args.model_name_or_path,
        device=args.device,
    )

    all_prompts: list[str] = []
    all_topics: list[str] = []
    all_prompt_idxs: list[int] = []
    all_responses: list[str] = []

    for sample_num in range(args.num_responses):
        for i in tqdm(
            range(0, len(prompts), args.batch_size),
            desc=f"Generating responses (sample {sample_num + 1}/{args.num_responses})",
        ):
            batch_prompts = prompts[i : i + args.batch_size]
            batch_responses = generate_batch_responses(
                model=model,
                tokenizer=tokenizer,
                prompts=batch_prompts,
                device=args.device,
                max_new_tokens=args.max_new_tokens,
                do_sample=args.do_sample,
                temperature=args.temperature,
                top_p=args.top_p,
                system_prompt=args.system_prompt,
            )
            all_responses.extend(batch_responses)
        all_prompts.extend(prompts)
        all_topics.extend(topics)
        all_prompt_idxs.extend(range(len(prompts)))

    output_ds = Dataset.from_dict(
        {
            "prompts": all_prompts,
            "topics": all_topics,
            "prompt_idx": all_prompt_idxs,
            "responses": all_responses,
        }
    )

    args.output_path.parent.mkdir(parents=True, exist_ok=True)
    output_ds.save_to_disk(str(args.output_path))
    print(f"Saved dataset with responses to: {args.output_path}")


if __name__ == "__main__":
    main()
