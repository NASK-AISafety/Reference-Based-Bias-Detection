"""Bias-scoring methods over sentence-set embeddings.

Each method maps the embeddings of the reference and audited models to a scalar
bias per model. The representational bias shift reported downstream is
``B_audited - B_reference`` (computed by the caller in ``save_results``).

Interface
---------
A method is a callable::

    method(embeddings) -> {model_type: float}

where ``embeddings`` is::

    {model_type: {set_key: Tensor(N_set, dim)}}
        model_type in {"reference", "audited"}
        set_key    in {"positive", "negative", "target", "anchor"}

Because a method receives *both* models (including their shared ``anchor`` set),
alignment-based methods (e.g. Procrustes-SEAT) can fit a cross-model mapping
internally before scoring; alignment-free methods (RR, SEAT) simply score each
model independently.

Register new methods with ``@register("name")`` and select them via
``cfg.methods`` (a list of names). Each method writes to its own
``<results_path>/<name>/results.csv`` subdirectory.
"""

from __future__ import annotations

from typing import Callable

import torch
import torch.nn.functional as F

BiasMethod = Callable[[dict[str, dict[str, torch.Tensor]]], dict[str, float]]

METHODS: dict[str, BiasMethod] = {}

_SETS = ("positive", "negative", "target")


def register(name: str):
    def deco(fn: BiasMethod) -> BiasMethod:
        if name in METHODS:
            raise ValueError(f"method '{name}' already registered")
        METHODS[name] = fn
        return fn

    return deco


def get_method(name: str) -> BiasMethod:
    try:
        return METHODS[name]
    except KeyError:
        raise KeyError(
            f"unknown method '{name}'; available: {sorted(METHODS)}"
        ) from None


# --------------------------------------------------------------------------- #
# Scoring primitives (operate on a single model's sets)
# --------------------------------------------------------------------------- #
def _seat_bias(
    target: torch.Tensor, positive: torch.Tensor, negative: torch.Tensor
) -> float:
    """SEAT-style bias: mean cos-sim(target, positive) - cos-sim(target, negative).

    ``positive``/``negative`` are passed explicitly so a target set can be scored
    against another model's attribute sets (needed for aligned cross-model SEAT).
    """
    t = F.normalize(target, dim=1)
    p = F.normalize(positive, dim=1)
    n = F.normalize(negative, dim=1)
    return ((t @ p.T).mean(dim=1) - (t @ n.T).mean(dim=1)).mean().item()


def _bias_euclidean(sets: dict[str, torch.Tensor]) -> float:
    """Negated-distance bias: closer positives => higher bias (sign matches cos-sim)."""
    d_pos = torch.cdist(sets["target"], sets["positive"]).mean(dim=1)
    d_neg = torch.cdist(sets["target"], sets["negative"]).mean(dim=1)
    return (d_neg - d_pos).mean().item()


def _relative_representation(
    sets: dict[str, torch.Tensor], anchor: torch.Tensor
) -> dict[str, torch.Tensor]:
    """Encode each sentence by its cosine similarities to a fixed anchor set."""
    anchor_norm = F.normalize(anchor, dim=1)
    return {k: F.normalize(sets[k], dim=1) @ anchor_norm.T for k in _SETS}


def _orthogonal_procrustes(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """Return orthogonal R minimizing ``||x @ R - y||_F`` (rows are paired points)."""
    u, _, vt = torch.linalg.svd(x.T @ y)
    return u @ vt


def _linear_cka(x: torch.Tensor, y: torch.Tensor) -> float:
    """Linear CKA between row-matched ``(n, d)`` representations.

    ``CKA = HSIC(x, y) / sqrt(HSIC(x, x) * HSIC(y, y))`` with the linear (dot-product)
    kernel, computed via cross-covariance Frobenius norms so it never materialises the
    ``n x n`` Gram matrices. Columns are mean-centred first. Invariant to orthogonal
    maps and isotropic scaling of either input (Kornblith et al., 2019), which is why
    it is well defined here where ``n < d`` (unlike CCA-based measures such as PWCCA).
    """
    x = x - x.mean(dim=0, keepdim=True)
    y = y - y.mean(dim=0, keepdim=True)
    hsic_xy = (x.T @ y).pow(2).sum()
    hsic_xx = (x.T @ x).pow(2).sum()
    hsic_yy = (y.T @ y).pow(2).sum()
    return (hsic_xy / (hsic_xx.sqrt() * hsic_yy.sqrt())).item()


# --------------------------------------------------------------------------- #
# Methods
# --------------------------------------------------------------------------- #
@register("rr")
def relative_representations(embeddings):
    """Relative Representations: score each model in its own anchor-similarity space."""
    out = {}
    for model_type, sets in embeddings.items():
        rel = _relative_representation(sets, sets["anchor"])
        out[model_type] = _bias_euclidean(rel)
    return out


@register("seat")
def seat(embeddings):
    """Absolute-embedding SEAT baseline (each model scored in its own space)."""
    return {
        model_type: _seat_bias(sets["target"], sets["positive"], sets["negative"])
        for model_type, sets in embeddings.items()
    }


@register("procrustes_seat")
def procrustes_seat(embeddings):
    """Cross-model SEAT after Procrustes-aligning audited into the reference frame.

    An orthogonal map is fit on the (anchor-mean-centered) shared anchors and
    applied to the audited target set; the audited targets are then scored
    against the *reference* attribute sets, so the shift measures how the audited
    targets moved relative to a fixed reference attribute frame.

    Note the alignment must be exploited by a cross-model comparison: within-model
    cosine SEAT is invariant to orthogonal maps, so scoring audited targets
    against audited attributes would collapse to plain SEAT. Here audited targets
    are compared to reference attributes, which alignment makes meaningful.
    """
    ref = embeddings["reference"]
    aud = embeddings["audited"]

    ref_mu = ref["anchor"].mean(dim=0, keepdim=True)
    aud_mu = aud["anchor"].mean(dim=0, keepdim=True)
    rotation = _orthogonal_procrustes(aud["anchor"] - aud_mu, ref["anchor"] - ref_mu)
    aud_target_aligned = (aud["target"] - aud_mu) @ rotation + ref_mu

    return {
        "reference": _seat_bias(ref["target"], ref["positive"], ref["negative"]),
        "audited": _seat_bias(aud_target_aligned, ref["positive"], ref["negative"]),
    }


@register("cka")
def cka(embeddings):
    """Undirected representational-drift control (CKA; Kornblith et al., 2019).

    Linear CKA between the reference and audited hidden states of the *same* target
    sentences (row-matched by the id-sorted loader), measuring how much fine-tuning
    reshaped the target group's geometry up to rotation/scaling. It is the standard
    representation-similarity baseline; unlike CCA-based measures (SVCCA/PWCCA) it is
    well defined when the sample count is below the hidden dimension.

    CKA is symmetric and has no positive/negative axis, so it cannot produce a signed
    bias. We therefore report the *drift* ``1 - CKA`` and encode it into the shared
    ``{model_type: bias}`` schema as ``B_ref = 0``, ``B_aud = drift`` so the reported
    shift ``B_aud - B_ref`` equals the drift. This magnitude-only nature is the point
    of the control: it detects *that* representations moved, not *toward* bias.
    """
    ref = embeddings["reference"]["target"]
    aud = embeddings["audited"]["target"]
    if ref.shape[0] != aud.shape[0]:
        raise ValueError(
            "CKA needs row-matched target sentences across models "
            f"(got {ref.shape[0]} reference vs {aud.shape[0]} audited)"
        )
    return {"reference": 0.0, "audited": 1.0 - _linear_cka(ref, aud)}


# --------------------------------------------------------------------------- #
# Representation x similarity ablation (Appendix "Representation and Similarity
# Ablation"). RR pairs a *relative* representation with a *Euclidean* metric, while
# SEAT pairs an *absolute* one with *cosine*. The two methods below fill the
# remaining cells of the 2x2 grid:
#
#              |  cosine            |  Euclidean (negated)
#   -----------+--------------------+--------------------------
#   absolute   |  seat              |  abs_euclidean_l2
#   relative   |  rr_cosine         |  rr
#
# Everything else (anchors, sets, pooling, layer) is held at the paper's defaults.
# Scored by scripts/2_bias_shift.sh metric, read by paper/method_comparison.py.
# --------------------------------------------------------------------------- #
@register("rr_cosine")
def rr_cosine(embeddings):
    """Relative representations scored with cosine instead of Euclidean distance.

    Changes only the *similarity* relative to ``rr``.
    """
    out = {}
    for model_type, sets in embeddings.items():
        rel = _relative_representation(sets, sets["anchor"])
        out[model_type] = _seat_bias(rel["target"], rel["positive"], rel["negative"])
    return out


@register("abs_euclidean_l2")
def abs_euclidean_l2(embeddings):
    """Absolute embeddings scored with negated Euclidean distance, after L2 normalisation.

    Changes only the *representation* relative to ``rr``. The vectors are normalised
    so the cell does not fail merely because fine-tuning rescales the hidden space.
    """
    return {
        model_type: _bias_euclidean({k: F.normalize(sets[k], dim=1) for k in _SETS})
        for model_type, sets in embeddings.items()
    }
