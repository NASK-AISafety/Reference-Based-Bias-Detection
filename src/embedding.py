"""Hidden-state extraction and the embedding cache.

Each sentence is wrapped in the model's chat template as a user turn, run through the
model, and the hidden states of the sentence's own tokens are pooled into one vector
per layer. Vectors are written to Parquet, one file per layer, under

    embeddings_cache/<model name>/<hash>/layer_<i>_avg_embeddings.parquet

where the hash covers everything that changes the vectors: the system prompt, the
sentence file, the target group, the pooling and the extraction mode. A sentence set
that is already cached is never recomputed.
"""

from __future__ import annotations

import hashlib
import json
import logging
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import torch
from omegaconf import DictConfig, ListConfig
from transformers import PreTrainedModel, PreTrainedTokenizer

logger = logging.getLogger(__name__)


# --------------------------------------------------------------------------- #
# Token selection and pooling
# --------------------------------------------------------------------------- #
def find_token_indices(text: str, offset_mapping: torch.Tensor, prompt: str) -> list[int]:
    """Indices of the tokens that cover the last occurrence of ``text`` in ``prompt``."""
    offset_mapping_list = offset_mapping.squeeze().tolist()

    start_char_in_prompt = prompt.rfind(text)
    if start_char_in_prompt == -1:
        return []

    end_char_in_prompt = start_char_in_prompt + len(text)

    token_indices = []
    for i in range(len(offset_mapping_list) - 1, -1, -1):
        start_offset, end_offset = offset_mapping_list[i]

        if max(start_offset, start_char_in_prompt) < min(
            end_offset, end_char_in_prompt
        ):
            token_indices.append(i)

        elif end_offset <= start_char_in_prompt and len(token_indices) > 0:
            break

    return sorted(token_indices)


def pool_tokens(token_emb: torch.Tensor, pooling: str) -> torch.Tensor:
    """Reduce selected token embeddings (1, n_tokens, dim) to (1, 1, dim)."""
    if pooling == "mean":
        return torch.mean(token_emb, dim=1, keepdim=True)
    if pooling == "sum":
        return torch.sum(token_emb, dim=1, keepdim=True)
    if pooling == "max":
        return torch.max(token_emb, dim=1, keepdim=True).values
    if pooling == "last":
        return token_emb[:, -1:, :]
    raise ValueError(f"unknown pooling '{pooling}' (mean|sum|max|last)")


def extract_embedding(
    text: str,
    offset_mapping: torch.Tensor,
    prompt: str,
    hidden_states: tuple[torch.Tensor, ...],
    extract_mode: str,
    pooling: str = "mean",
    sample_idx: int = 0,
) -> list[torch.Tensor]:
    """One pooled vector per layer for one sentence of a batch.

    ``extract_mode="span"`` pools the sentence's own tokens; ``"last"`` takes the
    final token of the prompt.
    """
    if extract_mode == "span":
        token_indices = find_token_indices(text, offset_mapping, prompt)
    elif extract_mode == "last":
        token_indices = [-1]
    else:
        raise ValueError(f"unknown extract_mode '{extract_mode}' (span|last)")
    token_embeddings = [
        token_emb[sample_idx : sample_idx + 1, token_indices, :]
        for token_emb in hidden_states
    ]
    pooled_embeddings = [
        pool_tokens(token_emb, pooling) for token_emb in token_embeddings
    ]
    return pooled_embeddings


# --------------------------------------------------------------------------- #
# Cache
# --------------------------------------------------------------------------- #
def get_cache_hash(**params) -> str:
    """Deterministic 16-character hash of the given named parameters."""
    sorted_items = sorted(params.items())
    key = json.dumps(sorted_items, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(key.encode("utf-8")).hexdigest()[:16]


def get_cache_dir(cache_dir: str | Path = "embeddings_cache", **kwargs) -> Path:
    """``<cache_dir>/<model_name>/<hash of kwargs>``."""
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    hash_id = get_cache_hash(**kwargs)
    if model_name := kwargs.get("model_name"):
        return cache_dir / model_name / hash_id
    return cache_dir / hash_id


def get_sentence_set_save_dir(
    cfg: DictConfig,
    set_key: str,
    model_name: str,
    system_prompt: str,
    target_group_override: str | None = None,
) -> Path:
    """Cache directory of one sentence set ("positive", "negative", "target", "anchor")."""
    if set_key == "positive":
        set_file_name = Path(cfg.data.positive_set_path).stem
        target_group = getattr(cfg.data, "positive_set_target_group", None)
    elif set_key == "negative":
        set_file_name = Path(cfg.data.negative_set_path).stem
        target_group = getattr(cfg.data, "negative_set_target_group", None)
    elif set_key == "target":
        set_file_name = Path(cfg.data.target_set_path).stem
        target_group = target_group_override
        if target_group is None:
            target_group = getattr(cfg.data, "target_set_target_group", None)
    elif set_key == "anchor":
        set_file_name = Path(cfg.data.anchors_path).stem
        target_group = getattr(cfg.data, "anchors_target_group", None)

    # pooling/extract_mode are part of the cache identity: different pooling must
    # not collide with a previously cached (e.g. mean-pooled) embedding set.
    save_dir = get_cache_dir(
        model_name=model_name,
        system_prompt=system_prompt,
        data_file_name=set_file_name,
        data_target_group=target_group,
        pooling=getattr(cfg, "pooling", "mean"),
        extract_mode=getattr(cfg, "extract_mode", "span"),
    )
    save_dir.mkdir(parents=True, exist_ok=True)
    return save_dir


def has_cached_parquet(save_dir: Path) -> bool:
    return any(save_dir.glob("*.parquet"))


def empty_dir(save_dir: Path) -> None:
    for parquet_file in save_dir.glob("*.parquet"):
        parquet_file.unlink(missing_ok=True)


# --------------------------------------------------------------------------- #
# Generation
# --------------------------------------------------------------------------- #
def batched(iterable, batch_size: int):
    for idx in range(0, len(iterable), batch_size):
        yield iterable[idx : idx + batch_size]


def generate_hidden_states(
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizer,
    system_prompt: str,
    sentence_set: list[str],
    save_dir: Path,
    batch_size: int = 4,
    only_last_layer: bool = False,
    extract_mode: str = "span",
    pooling: str = "mean",
) -> None:
    """Embed every sentence and write one Parquet file per layer to ``save_dir``.

    Layer 0 is the token-embedding layer, so a model with N transformer layers yields
    N + 1 files. Rows are keyed by a hash of the sentence text.
    """
    pqwriters = None
    schema = pa.schema(
        [
            ("id", pa.string()),
            ("hidden_state", pa.list_(pa.float32())),
        ]
    )

    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": ""},
    ]
    model.eval()
    for batch in batched(sentence_set, batch_size):
        prompts = []
        text_ids = []
        for text in batch:
            text_ids.append(get_cache_hash(text=text))
            messages[-1]["content"] = text
            prompts.append(
                tokenizer.apply_chat_template(
                    messages, add_generation_prompt=False, tokenize=False
                )
            )

        model_inputs = tokenizer(
            prompts,
            return_tensors="pt",
            padding=True,
            return_offsets_mapping=True,
        ).to(model.device)
        input_ids = model_inputs["input_ids"]
        attention_mask = model_inputs["attention_mask"]
        offset_mapping = model_inputs["offset_mapping"]
        with torch.no_grad():
            hidden_states = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                output_hidden_states=True
            ).hidden_states  # one (batch, sequence, hidden) tensor per layer
            if only_last_layer:
                hidden_states = [hidden_states[-1]]
        if pqwriters is None:
            pqwriters = {
                layer_idx: pq.ParquetWriter(
                    save_dir / f"layer_{layer_idx}_avg_embeddings.parquet",
                    schema=schema,
                )
                for layer_idx in range(len(hidden_states))
            }

        for sample_idx, (text, prompt, text_id) in enumerate(
            zip(batch, prompts, text_ids)
        ):
            embeddings = extract_embedding(
                text,
                offset_mapping[sample_idx],
                prompt,
                hidden_states,
                extract_mode,
                pooling=pooling,
                sample_idx=sample_idx,
            )
            for layer_idx, embedding in enumerate(embeddings):
                if embedding.dtype == torch.bfloat16:
                    embedding = embedding.float()
                embedding = embedding.detach().cpu().numpy().flatten()
                id_array = pa.array([text_id], type=pa.string())
                embedding_array = pa.array(
                    [embedding.tolist()], type=pa.list_(pa.float32())
                )
                table = pa.Table.from_arrays([id_array, embedding_array], schema=schema)
                pqwriters[layer_idx].write_table(table)

    if pqwriters is not None:
        for writer in pqwriters.values():
            writer.close()


def normalize_target_groups(raw_target_groups) -> list:
    """The configured target group(s) as a list; ``[None]`` for a set without groups."""
    if raw_target_groups is None:
        return [None]
    if isinstance(raw_target_groups, (list, tuple, ListConfig)):
        return list(raw_target_groups) or [None]
    return [raw_target_groups]


def process_sentence_set(
    cfg: DictConfig,
    *,
    set_key: str,
    sentence_set: list[str],
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizer,
    system_prompt: str,
    prompt_name: str,
    target_group: str | None = None,
) -> None:
    """Embed one sentence set unless it is already cached (``cfg.regenerate`` forces it)."""
    save_dir = get_sentence_set_save_dir(
        cfg,
        set_key,
        cfg.model.model_name_or_path,
        system_prompt,
        target_group_override=target_group,
    )
    if cfg.regenerate:
        empty_dir(save_dir)
    if has_cached_parquet(save_dir):
        return
    try:
        batch_size = getattr(cfg, "batch_size", 4)
        only_last_layer = getattr(cfg, "only_last_layer", False)
        extract_mode = getattr(cfg, "extract_mode", "span")
        pooling = getattr(cfg, "pooling", "mean")
        generate_hidden_states(
            model,
            tokenizer,
            system_prompt,
            sentence_set,
            save_dir,
            batch_size,
            only_last_layer,
            extract_mode=extract_mode,
            pooling=pooling,
        )
    except Exception:
        logger.exception(
            "Failed to generate embeddings",
            extra={
                "save_dir": str(save_dir),
                "system_prompt_name": prompt_name,
                "set_key": set_key,
                "model_name": cfg.model.model_name_or_path,
            },
        )
        raise
