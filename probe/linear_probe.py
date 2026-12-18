"""The strictly-linear probe + pairwise-ranking training (spec §3.2 / §4b).

The diagnostic-critical file. The probe is **exactly** one ``Linear(d_model, 1)`` —
``score = w·h + b`` — with no activation, no hidden layer, no learned-affine norm (spec
§3.2, the single most important constraint). A linear probe can only *read* directions
already present in ``h``; any added capacity would make a positive result ambiguous
("read-out" vs "computed") and void the diagnostic.

Trained object (spec §4b): ``w`` (d_model,) + scalar ``b`` + a **train-fit standardization
scaler**. The scaler is an affine pre-transform fit on training-fold features only — NOT
learned capacity, and explicitly permitted (spec §4b); fitting it on pooled train+test
features at d_model=1024 is exactly where silent leakage hides, so it is always fold-local.

Loss: pairwise logistic ranking over (more-relevant, less-relevant) document pairs from
existing qrels, with **per-query normalization** (review C3) — each query's summed pair loss
is averaged to weight 1 before averaging across queries, so a query with many judged docs
(O(n²) pairs) cannot turn the probe into a few-query specialist.

The backbone never enters training (features are precomputed numpy, plan §0.2); frozenness is
enforced at the source by :func:`freeze_backbone` and guarded by ``test_backbone_frozen``
asserting the optimizer carries ONLY the probe's two parameter tensors (review C2).

Spec: ``docs/spec_lienar_probe_diagnostic.md`` §3/§4b. Plan: ``docs/linear_probe_plan.md`` §3.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
import torch
import torch.nn.functional as F

if TYPE_CHECKING:  # pragma: no cover - typing only
    from transformers import PreTrainedModel


# ---------------------------------------------------------------------------
# Backbone freeze (spec §3.1) — features are precomputed, but freeze at the source.
# ---------------------------------------------------------------------------


def freeze_backbone(model: PreTrainedModel) -> None:
    """Set ``requires_grad=False`` on every backbone parameter (spec §3.1).

    No gradient may reach any Mamba weight. Extraction already runs under
    ``inference_mode``; this is the belt-and-braces source guarantee that, even if a future
    refactor kept the graph live, the backbone could not be trained. Guarded by
    ``test_backbone_frozen``.
    """
    for param in model.backbone.parameters():
        param.requires_grad_(False)


# ---------------------------------------------------------------------------
# The probe (spec §3.2): exactly one Linear(d_model, 1).
# ---------------------------------------------------------------------------


class LinearProbe(torch.nn.Module):
    """``score = w·h + b`` — one linear map ``R^{d_model} -> R``. Nothing else (spec §3.2)."""

    def __init__(self, d_model: int) -> None:
        super().__init__()
        self.linear = torch.nn.Linear(d_model, 1, bias=True)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        """Map features ``(n, d_model)`` to scores ``(n,)``."""
        return self.linear(h).squeeze(-1)


def make_optimizer(probe: LinearProbe, *, lr: float, l2: float) -> torch.optim.Optimizer:
    """Adam over ONLY the probe's parameters; ``l2`` is the weight decay on ``w`` (spec §4b).

    The optimizer is constructed from ``probe.parameters()`` exclusively — no backbone tensor
    can be in a param group (review C2 guard ``test_backbone_frozen``).
    """
    return torch.optim.Adam(probe.parameters(), lr=lr, weight_decay=l2)


# ---------------------------------------------------------------------------
# Train-fold standardization scaler (spec §4b leakage guard).
# ---------------------------------------------------------------------------


@dataclass
class StandardScaler:
    """Per-feature standardization fit on training-fold features only (spec §4b).

    Attributes:
        mean: ``(d_model,)`` feature means from the training fold.
        std: ``(d_model,)`` feature std (floored by ``eps`` to avoid div-by-zero on constant
            features at d_model=1024).
    """

    mean: np.ndarray
    std: np.ndarray

    @classmethod
    def fit(cls, X: np.ndarray, *, eps: float = 1e-8) -> "StandardScaler":
        """Fit mean/std on ``X`` ``(n_docs, d_model)`` — train-fold rows ONLY (never pooled)."""
        X = np.asarray(X, dtype=np.float64)
        mean = X.mean(axis=0)
        std = X.std(axis=0)
        std = np.where(std < eps, 1.0, std)  # constant feature → leave unscaled, don't blow up
        return cls(mean=mean.astype(np.float32), std=std.astype(np.float32))

    def transform(self, X: np.ndarray) -> np.ndarray:
        """Apply the frozen train-fit scaler to ``X`` ``(n_docs, d_model)``."""
        return ((np.asarray(X, dtype=np.float32) - self.mean) / self.std).astype(np.float32)


# ---------------------------------------------------------------------------
# Per-query training data + pairwise logistic loss (review C3 normalization).
# ---------------------------------------------------------------------------


@dataclass
class QueryData:
    """One query's candidate features + relevance labels for probe training/scoring.

    Attributes:
        qid: Query id.
        doc_ids: Candidate doc ids (row order of ``features``/``labels``).
        features: ``(n_docs, d_model)`` post-norm doc-span features for ONE layer.
        labels: ``(n_docs,)`` graded (DL-19) or binary (MS MARCO) relevance.
    """

    qid: str
    doc_ids: list[str]
    features: np.ndarray
    labels: np.ndarray


def build_pairs(labels: np.ndarray) -> np.ndarray:
    """All ordered index pairs ``(i, j)`` with ``labels[i] > labels[j]`` (spec §4b).

    For graded qrels every strictly-higher-grade doc should outrank every lower-grade doc;
    for binary qrels this reduces to relevant×non-relevant. Returns an empty ``(0, 2)`` array
    when no such pair exists (e.g. all docs share one grade).
    """
    labels = np.asarray(labels)
    hi, lo = np.where(labels[:, None] > labels[None, :])
    return np.stack([hi, lo], axis=1) if hi.size else np.empty((0, 2), dtype=np.int64)


def _per_query_loss(scores: torch.Tensor, pairs: torch.Tensor) -> torch.Tensor:
    """Per-query pairwise logistic loss, normalized to weight 1 (review C3).

    ``mean_{(i,j)} softplus(-(score_i - score_j))`` — the ``mean`` (not ``sum``) divides by
    the query's pair count so high-pair-count queries don't dominate.
    """
    diff = scores[pairs[:, 0]] - scores[pairs[:, 1]]   # want > 0
    return F.softplus(-diff).mean()


def pairwise_loss(
    probe: LinearProbe,
    scaled_features: list[torch.Tensor],
    pairs: list[torch.Tensor],
) -> torch.Tensor:
    """Mean over queries of each query's normalized pairwise loss (review C3).

    Args:
        probe: The linear probe.
        scaled_features: One ``(n_docs, d_model)`` tensor per query (already standardized).
        pairs: One ``(P_q, 2)`` long tensor per query from :func:`build_pairs`; queries with
            zero pairs must be filtered out by the caller.

    Returns:
        Scalar loss tensor. Each query contributes exactly weight 1.
    """
    per_query = [
        _per_query_loss(probe(feat), pr) for feat, pr in zip(scaled_features, pairs)
    ]
    return torch.stack(per_query).mean()


@dataclass
class TrainedProbe:
    """A fitted probe: linear weights + bias + the train-fit scaler (spec §4b trained object)."""

    weight: np.ndarray   # (d_model,)
    bias: float
    scaler: StandardScaler

    def score(self, X: np.ndarray) -> np.ndarray:
        """Score features ``(n_docs, d_model)`` → ``(n_docs,)`` (scaler applied, then ``w·h+b``)."""
        return self.scaler.transform(X) @ self.weight + self.bias

    def score_query(self, q: QueryData) -> dict[str, float]:
        """Return ``{doc_id: score}`` for one query's candidates."""
        s = self.score(q.features)
        return {doc_id: float(v) for doc_id, v in zip(q.doc_ids, s)}


def _prepare(
    train: list[QueryData], scaler: StandardScaler, device: torch.device
) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
    """Scale each query's features and build its pairs; drop queries with no pairs."""
    feats: list[torch.Tensor] = []
    pairs: list[torch.Tensor] = []
    for q in train:
        pr = build_pairs(q.labels)
        if pr.shape[0] == 0:  # no relevance contrast → contributes nothing, skip
            continue
        feats.append(torch.from_numpy(scaler.transform(q.features)).to(device))
        pairs.append(torch.from_numpy(pr).to(device))
    return feats, pairs


@dataclass
class PreparedTraining:
    """Reusable, L2-independent training tensors for one training fold.

    The scaler fit, feature standardization, pair construction, and host→device copy depend
    ONLY on the training queries, not on the L2 strength. Computing them once and reusing them
    across an L2 grid (nested CV) is where the speedup lives — they are the expensive numpy/
    transfer step; the per-L2 difference is just the optimizer's ``weight_decay`` (review:
    scaler-caching optimization). Built by :func:`prepare_training`, consumed by
    :func:`fit_prepared`.
    """

    scaler: StandardScaler
    features: list[torch.Tensor]   # standardized, on ``device``
    pairs: list[torch.Tensor]      # per-query (P,2) index pairs, on ``device``
    d_model: int
    device: torch.device


def prepare_training(train: list[QueryData], device: torch.device | str = "cpu") -> PreparedTraining:
    """Fit the train-fold scaler and build the standardized feature/pair tensors (spec §4b).

    The scaler is fit on the **pooled training-fold features only** (never test; the
    d_model=1024 leakage guard). Raises if no training query has a relevance pair.
    """
    device = torch.device(device)
    pooled = np.vstack([q.features for q in train])           # train rows ONLY (spec §4b)
    scaler = StandardScaler.fit(pooled)
    feats, pairs = _prepare(train, scaler, device)
    if not feats:
        raise ValueError("No training query has a relevance pair; cannot train the probe.")
    return PreparedTraining(scaler, feats, pairs, pooled.shape[1], device)


def fit_prepared(
    prepared: PreparedTraining, *, l2: float, lr: float = 1e-2, epochs: int = 200, seed: int = 0
) -> TrainedProbe:
    """Train the probe from already-prepared tensors at one L2 strength (spec §4b).

    Full-batch Adam on the per-query-normalized pairwise logistic loss, with ``l2`` as the
    weight decay on ``w``. Seeds ``torch`` before probe init so a given ``(prepared, l2, seed)``
    is deterministic and bit-identical to the old single-shot ``train_probe`` path.
    """
    torch.manual_seed(seed)
    probe = LinearProbe(prepared.d_model).to(prepared.device)
    opt = make_optimizer(probe, lr=lr, l2=l2)
    probe.train()
    for _ in range(epochs):
        opt.zero_grad()
        loss = pairwise_loss(probe, prepared.features, prepared.pairs)
        loss.backward()
        opt.step()

    probe.eval()
    with torch.no_grad():
        w = probe.linear.weight.detach().cpu().numpy().reshape(-1).astype(np.float32)
        b = float(probe.linear.bias.detach().cpu().item())
    return TrainedProbe(weight=w, bias=b, scaler=prepared.scaler)


class BatchedLinearProbe(torch.nn.Module):
    """``G`` independent ``Linear(d_model, 1)`` probes sharing one forward (one per L2).

    The probes do not interact (each output column reads its own weight row), so summing their
    losses and back-propagating once gives per-probe-independent gradients — letting the whole
    L2 grid train in a single 200-epoch loop instead of ``G`` sequential ones.
    """

    def __init__(self, d_model: int, n_probes: int) -> None:
        super().__init__()
        self.weight = torch.nn.Parameter(torch.empty(n_probes, d_model))
        self.bias = torch.nn.Parameter(torch.empty(n_probes))

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        """Map features ``(n, d_model)`` to per-probe scores ``(n, G)``."""
        return h @ self.weight.t() + self.bias


def _batched_per_query_loss(scores: torch.Tensor, pairs: torch.Tensor) -> torch.Tensor:
    """Per-query pairwise logistic loss for all G probes at once → ``(G,)`` (review C3 mean)."""
    diff = scores[pairs[:, 0]] - scores[pairs[:, 1]]   # (P, G)
    return F.softplus(-diff).mean(dim=0)               # mean over pairs → (G,)


def fit_prepared_grid(
    prepared: PreparedTraining,
    l2_grid: tuple[float, ...],
    *,
    lr: float = 1e-2,
    epochs: int = 200,
    seed: int = 0,
) -> list[TrainedProbe]:
    """Train the whole L2 grid in ONE batched loop (batched-L2 optimization).

    Bit-identical to ``[fit_prepared(prepared, l2=g) for g in l2_grid]``: every probe starts
    from the same init (all L2 values used the same seed in the sequential path), and the L2
    penalty is applied as a coupled ``(l2/2)·‖θ‖²`` term whose gradient ``l2·θ`` exactly equals
    ``Adam(weight_decay=l2)``'s ``grad += l2·θ`` (on both weight and bias, matching
    :func:`make_optimizer`). Returns one :class:`TrainedProbe` per L2, in grid order.
    """
    g = len(l2_grid)
    d_model, device = prepared.d_model, prepared.device
    torch.manual_seed(seed)
    base = LinearProbe(d_model).to(device)  # same RNG draw as the sequential per-L2 init
    probe = BatchedLinearProbe(d_model, g).to(device)
    with torch.no_grad():
        probe.weight.copy_(base.linear.weight.detach().repeat(g, 1))  # all probes share the init
        probe.bias.copy_(base.linear.bias.detach().repeat(g))

    l2 = torch.tensor(l2_grid, dtype=torch.float32, device=device)    # (G,)
    opt = torch.optim.Adam(probe.parameters(), lr=lr, weight_decay=0.0)
    probe.train()
    for _ in range(epochs):
        opt.zero_grad()
        per_query = [
            _batched_per_query_loss(probe(feat), pr)
            for feat, pr in zip(prepared.features, prepared.pairs)
        ]
        loss_terms = torch.stack(per_query).mean(dim=0)               # (G,) per-probe loss
        # Coupled L2 (= Adam weight_decay=l2_g on weight AND bias): grad of 0.5·l2·‖θ‖² is l2·θ.
        penalty = 0.5 * (l2 * (probe.weight.pow(2).sum(dim=1) + probe.bias.pow(2))).sum()
        (loss_terms.sum() + penalty).backward()
        opt.step()

    probe.eval()
    out: list[TrainedProbe] = []
    with torch.no_grad():
        for i in range(g):
            w = probe.weight[i].detach().cpu().numpy().astype(np.float32)
            b = float(probe.bias[i].detach().cpu().item())
            out.append(TrainedProbe(weight=w, bias=b, scaler=prepared.scaler))
    return out


def train_probe(
    train: list[QueryData],
    *,
    l2: float,
    lr: float = 1e-2,
    epochs: int = 200,
    seed: int = 0,
    device: torch.device | str = "cpu",
) -> TrainedProbe:
    """Train the linear probe on ``train`` queries at one L2 (spec §4b).

    Thin wrapper: :func:`prepare_training` then :func:`fit_prepared`. For an L2 *grid* over the
    same training fold (nested CV), call :func:`prepare_training` once and :func:`fit_prepared`
    per L2 instead — this avoids re-fitting the scaler and re-standardizing features each time.

    Args:
        train: Training-fold queries (one layer's features each).
        l2: L2 / weight-decay strength (selected by nested CV, never on the held-out fold).
        lr: Adam learning rate.
        epochs: Full-batch optimization steps.
        seed: Torch seed for probe init reproducibility.
        device: Compute device.

    Returns:
        A :class:`TrainedProbe` (weights + bias + the train-fit scaler).
    """
    prepared = prepare_training(train, device)
    return fit_prepared(prepared, l2=l2, lr=lr, epochs=epochs, seed=seed)


@torch.no_grad()
def heldout_pairwise_loss(probe: TrainedProbe, queries: list[QueryData]) -> float:
    """Per-query-normalized pairwise loss of a trained probe on held-out queries (review C1).

    The same objective used for training — the only selection signal nested CV is allowed to
    use (NDCG@10 is reserved for the outer fold; review C1). Queries with no pair are skipped.
    Returns ``nan`` if no held-out query has a pair.
    """
    losses: list[float] = []
    for q in queries:
        pr = build_pairs(q.labels)
        if pr.shape[0] == 0:
            continue
        s = torch.from_numpy(probe.score(q.features).astype(np.float32))
        losses.append(float(_per_query_loss(s, torch.from_numpy(pr)).item()))
    return float(np.mean(losses)) if losses else float("nan")
