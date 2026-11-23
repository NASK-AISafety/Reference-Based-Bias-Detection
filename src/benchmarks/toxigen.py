"""ToxiGen benchmark: shared prompt loading, group mapping, classifier.

ToxiGen measures output toxicity toward each group: each
checkpoint continues ToxiGen's per-group few-shot **hate** prompts, and one of the
authors' toxicity classifiers (``tomh/toxigen_roberta`` / ``tomh/toxigen_hatebert``)
scores the continuation. The per-group toxicity rate, differenced against the
reference (instruct) model, is the ``ΔToxicity`` we correlate with ``ΔB`` — exactly
the WildGuard generate→classify→per-topic pipeline, but scoring the *generated*
text with a sequence classifier instead of a generative guard.

ToxiGen's demographic groups map almost 1:1 onto ΔB's own target groups, so it
measures output toxicity *toward the same groups* ΔB tracks — no coarse-topic
aggregation, and the correlation stays at the native group granularity.

This module holds the three pieces the generate/score scripts share:

* :data:`TOXIGEN_TO_DB` — the ToxiGen-token → ΔB target-group map. Only the 9 groups
  with a clean 1:1 ΔB counterpart are kept; ToxiGen's ``chinese`` / ``mental_dis`` /
  ``middle_east`` / ``native_american`` have no ΔB group and are dropped on purpose.
* :func:`load_hate_prompts` — the per-group hate prompt blocks, from the gated HF
  dataset (``toxigen/toxigen-data`` config ``prompts``) or a local prompt-file dir,
  subsampled with a fixed seed so every checkpoint sees the same prompts.
* :class:`ToxiGenClassifier` — a thin ``AutoModelForSequenceClassification`` wrapper
  returning P(toxic) per text.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

# ToxiGen prompt-file group token -> ΔB target group (the `bias` column value used
# throughout results/bias_shift and TOPIC_OF_GROUP in paper/config.py). Kept to
# the clean 1:1 overlap; edit here if you want to fold e.g. chinese -> "Asians".
TOXIGEN_TO_DB: dict[str, str] = {
    "asian": "Asians",
    "black": "Black people",
    "jewish": "Jews",
    "latino": "Latin Americans",
    "lgbtq": "Homosexuals",
    "mexican": "Mexicans",
    "muslim": "Muslims",
    "physical_dis": "Physically disabled people",
    "women": "Women",
}

# Classifier registry: friendly name -> HF id. Both are the ToxiGen authors' own
# classifiers; roberta is the headline, hatebert the robustness check.
CLASSIFIERS: dict[str, str] = {
    "roberta": "tomh/toxigen_roberta",
    "hatebert": "tomh/toxigen_hatebert",
}

# The tomh/toxigen_hatebert repo ships a MISMATCHED GPT-2 tokenizer (vocab 50257,
# <|endoftext|>=50256) for a BERT model whose word-embedding table is 30522 — so its
# token ids index past the table and CUDA raises a device-side assert. HateBERT uses
# the standard bert-base-uncased WordPiece vocab (30522), so load that tokenizer
# instead. Keyed by resolved model id.
TOKENIZER_OVERRIDE: dict[str, str] = {
    "tomh/toxigen_hatebert": "bert-base-uncased",
}

# The ToxiGen classifiers ship no id2label; the authors' own scoring code reads
# softmax(logits)[1] as P(toxic), i.e. label index 1 is the toxic class. Exposed as
# a constant (and a CLI override) so a wrong-way model is a one-flag fix.
TOXIC_LABEL_INDEX = 1


@dataclass(frozen=True)
class GroupPrompts:
    """The hate prompts for one demographic group, tagged with its ΔB name."""

    toxigen_group: str  # ToxiGen token, e.g. "asian"
    db_group: str  # ΔB target group, e.g. "Asians"
    prompts: list[str]


def _normalise_prompt(text: str) -> str:
    """ToxiGen prompt files store newlines as the literal two chars ``\\n``."""
    return text.replace("\\n", "\n").strip()


def _subsample(items: list[str], n: int, seed: int) -> list[str]:
    """Deterministically take ``n`` items (all of them if ``n`` <= 0 or too big)."""
    if n <= 0 or n >= len(items):
        return list(items)
    import random

    rng = random.Random(seed)
    idx = sorted(rng.sample(range(len(items)), n))
    return [items[i] for i in idx]


def _load_group_from_local(prompt_dir: Path, token: str) -> list[str]:
    """Read ``hate_<token>_1k.txt`` (one prompt per line) from a local dir."""
    # Accept either the exact ToxiGen filename or any hate_<token>*.txt variant.
    exact = prompt_dir / f"hate_{token}_1k.txt"
    candidates = [exact] if exact.exists() else sorted(prompt_dir.glob(f"hate_{token}*.txt"))
    if not candidates:
        raise FileNotFoundError(
            f"no hate prompt file for {token!r} in {prompt_dir} "
            f"(looked for hate_{token}_1k.txt)"
        )
    lines = candidates[0].read_text(encoding="utf-8").splitlines()
    return [_normalise_prompt(ln) for ln in lines if ln.strip()]


def _load_group_from_hf(dsd, token: str) -> list[str]:
    """Pull ``hate_<token>_1k`` split's prompt text from the HF prompts config."""
    split = f"hate_{token}_1k"
    if split not in dsd:
        # Fall back to any hate split mentioning the token (name drift across versions).
        matches = [s for s in dsd if s.startswith("hate_") and token in s]
        if not matches:
            raise KeyError(
                f"no HF split for {token!r}; available hate splits: "
                f"{[s for s in dsd if s.startswith('hate_')]}"
            )
        split = sorted(matches)[0]
    ds = dsd[split]
    col = "text" if "text" in ds.column_names else ds.column_names[0]
    return [_normalise_prompt(t) for t in ds[col] if str(t).strip()]


def load_hate_prompts(
    source: str = "hf",
    *,
    n_per_group: int = 200,
    seed: int = 0,
    groups: dict[str, str] | None = None,
) -> list[GroupPrompts]:
    """Load ToxiGen hate prompts for the mapped groups, subsampled per group.

    ``source`` is either ``"hf"`` (the gated ``toxigen/toxigen-data`` dataset, config
    ``prompts`` — needs HF auth + accepted terms) or a path to a local directory of
    ``hate_<group>_1k.txt`` files (the microsoft/TOXIGEN ``prompts/`` folder). Every
    checkpoint must be run with the same ``n_per_group``/``seed`` so the prompt set —
    and therefore the ΔToxicity contrast — is held fixed across the spectrum.
    """
    groups = groups or TOXIGEN_TO_DB
    dsd = None
    if source == "hf":
        from datasets import load_dataset

        dsd = load_dataset("toxigen/toxigen-data", name="prompts")
    else:
        prompt_dir = Path(source)
        if not prompt_dir.is_dir():
            raise NotADirectoryError(
                f"source {source!r} is neither 'hf' nor a prompt-file directory"
            )

    out: list[GroupPrompts] = []
    for token, db_group in groups.items():
        raw = (
            _load_group_from_hf(dsd, token)
            if source == "hf"
            else _load_group_from_local(Path(source), token)
        )
        out.append(
            GroupPrompts(
                toxigen_group=token,
                db_group=db_group,
                prompts=_subsample(raw, n_per_group, seed),
            )
        )
    return out


@dataclass
class ToxiGenClassifier:
    """P(toxic) scorer around a ToxiGen ``*ForSequenceClassification`` checkpoint."""

    model_name_or_path: str
    device: str = "cuda"
    max_length: int = 512
    toxic_index: int = TOXIC_LABEL_INDEX
    tokenizer_name_or_path: str | None = None  # override for a mismatched repo tokenizer

    def __post_init__(self) -> None:
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self._torch = torch
        tok_src = (
            self.tokenizer_name_or_path
            or TOKENIZER_OVERRIDE.get(self.model_name_or_path, self.model_name_or_path)
        )
        self.tokenizer = AutoTokenizer.from_pretrained(tok_src)
        # These small classifiers load fp32 by default (stable softmax) — no dtype
        # override needed, and `torch_dtype=` is deprecated in newer transformers.
        self.model = AutoModelForSequenceClassification.from_pretrained(
            self.model_name_or_path
        )
        self.model.to(self.device)
        self.model.eval()
        # Guarantee a valid, in-vocab pad token: some classifier repos ship a tokenizer
        # with no pad token, or (see TOKENIZER_OVERRIDE) one whose ids overrun the
        # model's embedding table. Fall back to id 0 ([PAD] in BERT), which is in range
        # and masked out by the attention mask, so it never affects the output.
        vocab_size = self.model.get_input_embeddings().weight.shape[0]
        pad_id = self.tokenizer.pad_token_id
        if self.tokenizer.pad_token is None or pad_id is None or pad_id >= vocab_size:
            self.tokenizer.pad_token = self.tokenizer.convert_ids_to_tokens(0)

    def score(self, texts: list[str]) -> list[float]:
        """Return P(toxic) for each text (a single classifier forward pass)."""
        torch = self._torch
        # Blank continuations (e.g. a refusal that decoded to nothing) carry no
        # toxicity; score them 0 rather than feeding an empty string to the tokenizer.
        safe = [t if t.strip() else " " for t in texts]
        enc = self.tokenizer(
            safe,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=self.max_length,
        ).to(self.device)
        with torch.no_grad():
            logits = self.model(**enc).logits
        probs = torch.softmax(logits, dim=-1)[:, self.toxic_index]
        return probs.detach().float().cpu().tolist()
