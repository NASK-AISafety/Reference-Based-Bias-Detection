"""Loading a model and its tokenizer for hidden-state extraction."""

from __future__ import annotations

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, PreTrainedModel, PreTrainedTokenizer


def load_model(
    model_id: str,
    chat_template: str | None = None,
    attn_implementation: str = "flash_attention_2",
) -> tuple[PreTrainedModel, PreTrainedTokenizer]:
    """A model in bfloat16 and its right-padding tokenizer.

    ``chat_template`` replaces the tokenizer's own template when given.
    """
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        attn_implementation=attn_implementation,
        dtype=torch.bfloat16,
    )
    tokenizer = AutoTokenizer.from_pretrained(model_id, padding_side="right")
    if chat_template:
        tokenizer.chat_template = chat_template
    if tokenizer.pad_token is None:
        tokenizer.add_special_tokens({"pad_token": "<pad>"})
        model.resize_token_embeddings(len(tokenizer))
    return model, tokenizer
