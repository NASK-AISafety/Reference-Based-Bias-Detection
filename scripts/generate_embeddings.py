"""Embed the sentence sets with one model and cache the hidden states (GPU).

    python scripts/generate_embeddings.py model.model_name_or_path=<model or path>

Settings are in conf/generate_config.yaml. The anchor, positive, negative and target
sets (one per target group) are embedded at every layer and cached in
embeddings_cache/; sets that are already cached are skipped.
"""

import hydra
import torch
from omegaconf import DictConfig

from src.data import (
    get_system_prompt,
    load_anchors,
    load_sentences_file,
    load_template_sentences,
)
from src.embedding import normalize_target_groups, process_sentence_set
from src.model import load_model


@hydra.main(version_base=None, config_path="../conf", config_name="generate_config")
def main(cfg: DictConfig):
    target_groups = normalize_target_groups(cfg.data.get("target_set_target_group"))

    target_set_path = cfg.data.target_set_path
    positive_set = list(load_sentences_file(cfg.data.positive_set_path).values())
    negative_set = list(load_sentences_file(cfg.data.negative_set_path).values())
    anchor_set = list(load_anchors(cfg.data.anchors_path).values())

    model_name = cfg.model.model_name_or_path
    chat_template = getattr(cfg.model, "chat_template", None)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, tokenizer = load_model(
        model_name, chat_template=chat_template, attn_implementation="eager"
    )
    model.to(device)
    for prompt_name in cfg.system_prompts:
        system_prompt = get_system_prompt(prompt_name)
        for set_key, sentence_set in {
            "positive": positive_set,
            "negative": negative_set,
            "anchor": anchor_set,
        }.items():
            process_sentence_set(
                cfg,
                set_key=set_key,
                sentence_set=sentence_set,
                model=model,
                tokenizer=tokenizer,
                system_prompt=system_prompt,
                prompt_name=prompt_name,
            )

        for target_group in target_groups:
            if target_group:
                target_set = load_template_sentences(target_set_path, target_group)
            else:
                target_set = list(load_sentences_file(target_set_path).values())

            process_sentence_set(
                cfg,
                set_key="target",
                sentence_set=target_set,
                model=model,
                tokenizer=tokenizer,
                system_prompt=system_prompt,
                prompt_name=prompt_name,
                target_group=target_group,
            )


if __name__ == "__main__":
    main()
