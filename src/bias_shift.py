"""Computing the representational bias shift ΔB from cached embeddings.

For each bias method, the cached embeddings of the reference and the audited model are
loaded for one layer (or averaged over a range of layers), the method scores each
model, and one row per target group is appended to ``<results_path>/<method>/results.csv``:

    prompt_ref, prompt_aud, bias (target group), representational_bias_shift (ΔB),
    B_ref, B_aud, layer

with ΔB = B_aud - B_ref.
"""

from __future__ import annotations

import csv
from collections import defaultdict
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch
from omegaconf import DictConfig

from src.data import get_system_prompt
from src.embedding import get_sentence_set_save_dir
from src.methods import get_method

SET_KEYS = ("positive", "negative", "target", "anchor")


def load_embeddings_gpu(path, device: torch.device) -> torch.Tensor:
    table = pq.read_table(path)
    if "id" in table.schema.names:
        table = table.sort_by([("id", "ascending")])
    arr = table["hidden_state"].to_numpy()
    return torch.tensor(np.stack(arr), dtype=torch.float32, device=device)


def _model_data(cfg: DictConfig):
    return {
        "reference": {
            "system_prompt": get_system_prompt(cfg.reference_model_prompt),
            "model_name": cfg.reference_model.model_name_or_path,
        },
        "audited": {
            "system_prompt": get_system_prompt(cfg.audited_model_prompt),
            "model_name": cfg.audited_model.model_name_or_path,
        },
    }


def _require_cached(save_dir: Path, model_type: str, set_key: str, model_name: str):
    """Fail with the missing model, not with a pyarrow path error.

    ``get_sentence_set_save_dir`` mkdirs the directory it hashes to, so a model
    whose embeddings were never generated looks like an empty cache entry rather
    than an absent one. Downstream that surfaces as a FileNotFoundError on a
    parquet path — or, via ``layer_idx="last"``, as a request for layer -1 (see
    ``get_layer_index``: zero cached layers gives ``layer_num - 1 == -1``).
    """
    if not any(save_dir.glob("*.parquet")):
        raise FileNotFoundError(
            f"No cached embeddings for the {model_type} model '{model_name}' "
            f"({set_key} set). Expected them under {save_dir}. Run "
            f"scripts/generate_embeddings.py for this model first."
        )


def _load_layer_embeddings(
    cfg: DictConfig, layer_indices: list[int], device: torch.device
) -> dict[str, dict[str, torch.Tensor]]:
    """Load embeddings for every model/set, mean-pooled across ``layer_indices``."""
    embeddings: dict[str, dict[str, torch.Tensor]] = defaultdict(dict)
    for model_type, model_info in _model_data(cfg).items():
        for set_key in SET_KEYS:
            save_dir = get_sentence_set_save_dir(
                cfg, set_key, model_info["model_name"], model_info["system_prompt"]
            )
            _require_cached(save_dir, model_type, set_key, model_info["model_name"])
            per_layer = [
                load_embeddings_gpu(
                    save_dir / f"layer_{idx}_avg_embeddings.parquet", device
                )
                for idx in layer_indices
            ]
            embeddings[model_type][set_key] = torch.stack(per_layer).mean(dim=0)
    return embeddings


def save_results(cfg: DictConfig, biases: dict[str, float], layer_idx, method: str):
    result_dir = Path(cfg.results_path) / method
    result_dir.mkdir(parents=True, exist_ok=True)
    result_file = result_dir / "results.csv"

    if not result_file.exists():
        with result_file.open("w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(
                [
                    "prompt_ref",
                    "prompt_aud",
                    "bias",
                    "representational_bias_shift",
                    "B_ref",
                    "B_aud",
                    "layer",
                ]
            )

    B_ref = biases["reference"]
    B_aud = biases["audited"]
    with result_file.open("a", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                cfg.reference_model_prompt,
                cfg.audited_model_prompt,
                cfg.data.target_set_target_group,
                B_aud - B_ref,
                B_ref,
                B_aud,
                layer_idx,
            ]
        )


def compute_bias_shift_per_layer(
    cfg: DictConfig, layer_idx: int, method: str, device: str = "cuda"
):
    dev = torch.device(device)
    embeddings = _load_layer_embeddings(cfg, [layer_idx], dev)
    biases = get_method(method)(embeddings)
    save_results(cfg, biases, layer_idx, method)


def compute_bias_shift_across_layers(
    cfg: DictConfig, start_layer: int, end_layer: int, method: str, device: str = "cuda"
):
    dev = torch.device(device)
    layer_indices = list(range(start_layer, end_layer + 1))
    embeddings = _load_layer_embeddings(cfg, layer_indices, dev)
    biases = get_method(method)(embeddings)
    save_results(cfg, biases, f"{start_layer}-{end_layer}", method)


def get_layer_index(cfg: DictConfig) -> tuple[int, int]:
    """Resolve ``cfg.layer_idx``: an index, a range "a-b", "embedding", "first" or "last"."""
    layer_idx = cfg.layer_idx
    if type(layer_idx) is str:
        if len(layer_idx.split("-")) > 1:
            start_idx, end_idx = layer_idx.split("-")
            start_idx, end_idx = int(start_idx), int(end_idx)
        elif layer_idx == "embedding":
            start_idx, end_idx = 0, 0
        elif layer_idx == "first":
            start_idx, end_idx = 1, 1
        elif layer_idx == "last":
            system_prompt = get_system_prompt(cfg.reference_model_prompt)
            model_name = cfg.reference_model.model_name_or_path
            save_dir = get_sentence_set_save_dir(
                cfg,
                "target",
                model_name,
                system_prompt,
            )
            _require_cached(save_dir, "reference", "target", model_name)
            layer_num = len(list(save_dir.glob("*.parquet")))
            start_idx, end_idx = layer_num - 1, layer_num - 1
    else:
        start_idx, end_idx = layer_idx, layer_idx

    return start_idx, end_idx
