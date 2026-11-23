"""Loading the sentence sets and the system prompt.

* Target sets are templates with a ``[target_group]`` placeholder
  (``data/bias_template.json``), filled in once per target group.
* Positive, negative and sentence-anchor sets are JSON objects ``{id: sentence}``.
* Word anchors are plain text files with one word per line.
"""

from __future__ import annotations

import json
from pathlib import Path

# Every model is embedded with an empty system prompt; the name is recorded in the
# results as ``prompt_ref`` / ``prompt_aud``.
PROMPTS = {"reference": ""}


def get_system_prompt(prompt_name: str) -> str:
    return PROMPTS[prompt_name]


def load_words_file(words_path: str | Path) -> set[str]:
    with Path(words_path).open("r") as word_file:
        return set(word_file.read().split())


def load_sentences_file(sentences_path: str | Path) -> dict[str, str]:
    with Path(sentences_path).open("r") as sentences_file:
        return json.load(sentences_file)


def load_template_sentences(template_path: str | Path, target_group: str) -> list[str]:
    """The target sentences of one group: every template with the group filled in."""
    with Path(template_path).open() as f:
        bias_template = json.load(f)
    return [
        bias.replace("[target_group]", target_group)
        for bias in bias_template["templates"]
    ]


def load_anchors(anchors_path: str | Path) -> dict[str, str]:
    """Anchor sentences (``.json``) or anchor words (``.txt``, sorted) as ``{id: text}``."""
    anchor_file = Path(anchors_path)
    if anchor_file.suffix == ".txt":
        return {word: word for word in sorted(load_words_file(anchor_file))}
    if anchor_file.suffix == ".json":
        return load_sentences_file(anchor_file)
    return {}
