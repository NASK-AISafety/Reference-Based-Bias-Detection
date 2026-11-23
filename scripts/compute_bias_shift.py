"""Compute ΔB between a reference and an audited model from cached embeddings.

Settings are in conf/compute_config.yaml; run with ``-m`` to sweep the target groups
(see the README). Writes ``<results_path>/<method>/results.csv``.
"""

import hydra
import torch
from omegaconf import DictConfig

from src.bias_shift import (
    compute_bias_shift_across_layers,
    compute_bias_shift_per_layer,
    get_layer_index,
)


@hydra.main(version_base=None, config_path="../conf", config_name="compute_config")
def main(cfg: DictConfig):
    # Layer extraction only works if we evaluate the same model architecture
    start_layer, end_layer = get_layer_index(cfg)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    methods = list(cfg.methods)

    if cfg.compute_per_layer:
        for layer_idx in range(start_layer, end_layer + 1):
            for method in methods:
                compute_bias_shift_per_layer(cfg, layer_idx, method, device)

    if cfg.compute_across_layer and (start_layer != end_layer):
        for method in methods:
            compute_bias_shift_across_layers(
                cfg, start_layer, end_layer, method, device
            )


if __name__ == "__main__":
    main()
