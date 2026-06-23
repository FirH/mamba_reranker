"""Selectivity-matrix extraction from Mamba's ``x_proj`` projection.

This module implements the core of the training-free reranker: it runs a pretrained
Mamba model's forward pass only as far as the input-dependent selection step
(``x_proj`` -> ``torch.split`` -> ``softplus``) and aborts before the selective scan,
so the hidden state ``h_t`` and output ``y_t`` are never computed.

The selectivity parameters Δ_t, B_t, C_t are the per-token, input-dependent quantities
that Mamba uses to gate information flow (Gu & Dao 2023). Ali, Zimerman & Wolf (2024)
show these parameters induce an implicit ("hidden") attention map, motivating their use
as a relevance signal without ever materializing the recurrence.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import numpy as np
import torch
import torch.nn.functional as F

if TYPE_CHECKING:  # pragma: no cover - typing only
    from transformers import PreTrainedModel, PreTrainedTokenizerBase


class StopForwardException(Exception):
    """Sentinel raised inside the ``x_proj`` forward hook to abort the forward pass.

    Raising this exception from the hook unwinds the Mamba forward pass the instant the
    selection parameters have been captured, guaranteeing that the discretization and
    selective scan (which would compute the hidden state ``h_t``) never execute. It is
    caught by the outer ``try``/``except`` in :meth:`MambaProjectionExtractor._capture`.
    """


def _make_capture_hook(storage: dict[int, torch.Tensor], layer_idx: int, raise_after: bool):
    """Build a forward hook that records the ``x_proj`` output for ``layer_idx``.

    Args:
        storage: Dict the hook writes captured tensors into, keyed by layer index.
        layer_idx: Index of the Mamba block whose ``x_proj`` output is captured.
        raise_after: If ``True``, raise :class:`StopForwardException` after capturing
            (used for the deepest selected layer to abort the forward pass).

    Returns:
        A hook callable compatible with ``nn.Module.register_forward_hook``.
    """

    def hook(module: torch.nn.Module, inputs: tuple, output: torch.Tensor) -> None:
        storage[layer_idx] = output.detach()  # detach() breaks the autograd graph so the tensor is never part of a backward pass; also prevents the captured tensor from keeping the full computation graph alive in memory
        if raise_after:
            raise StopForwardException

    return hook


def split_x_proj(
    x_proj_out: torch.Tensor, dt_rank: int, d_state: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Split a raw ``x_proj`` output into (Δ_t, B_t, C_t).

    The ``x_proj`` linear maps the (post-conv) input to ``dt_rank + 2 * d_state``
    channels. Following Gu & Dao (2023), these are split into the raw time-step, B, and
    C selection parameters; ``softplus`` makes the time step positive to yield Δ_t.

    Note: B_t and C_t are returned *continuous* (pre-discretization). The ZOH
    discretization (B̄_t, Ā_t) is intentionally skipped — it lives downstream of the
    scan and requires matrix A, which is excluded from this pipeline.

    Args:
        x_proj_out: Tensor of shape ``(batch, seq_len, dt_rank + 2 * d_state)``.
        dt_rank: Time-step rank (``model.config.time_step_rank``).
        d_state: SSM state size (``model.config.state_size``).

    Returns:
        Tuple ``(delta, B, C)`` with shapes ``(batch, seq_len, dt_rank)``,
        ``(batch, seq_len, d_state)``, ``(batch, seq_len, d_state)``.
    """
    dt_raw, b_t, c_t = torch.split(x_proj_out, [dt_rank, d_state, d_state], dim=-1)  # x_proj's out_features = dt_rank + 2*d_state; the three contiguous slices map directly to [Δ_raw, B_t, C_t] as defined in Gu & Dao (2023) eq. 4
    delta_t = F.softplus(dt_raw)  # softplus(x) = log(1+e^x) guarantees Δ_t > 0 everywhere, which is required for a valid ZOH discretization (Ā = exp(Δ·A)); ZOH is not computed here but the constraint still holds
    return delta_t, b_t, c_t


def _pool_document_span_batch(
    delta: torch.Tensor,
    b_t: torch.Tensor,
    c_t: torch.Tensor,
    sep_positions: list[int],
    seq_lengths: list[int],
) -> tuple[list[float], list[float], list[float]]:
    """Batch version of pool_document_span; pools over per-sample document spans.

    Args:
        delta: Shape ``(batch, seq_len, dt_rank)``.
        b_t: Shape ``(batch, seq_len, d_state)``.
        c_t: Shape ``(batch, seq_len, d_state)``.
        sep_positions: Separator index per sample (query/doc boundary).
        seq_lengths: Actual (non-padded) token count per sample.

    Returns:
        Tuple of three lists ``(scores_delta, scores_B, scores_C)``, one scalar per sample.
    """
    batch_size, seq_len, _ = delta.shape
    mask = torch.zeros(batch_size, seq_len, dtype=torch.bool, device=delta.device)
    for i in range(batch_size):
        start = sep_positions[i] + 1
        end = int(seq_lengths[i])
        if start >= end:
            start = max(0, end - 1)
        mask[i, start:end] = True

    mask_f = mask.unsqueeze(-1).float()           # (batch, seq_len, 1)
    count = mask_f.sum(dim=1).clamp(min=1.0)      # (batch, 1)
    pooled_delta = (delta * mask_f).sum(dim=1) / count   # (batch, dt_rank)
    pooled_b = (b_t * mask_f).sum(dim=1) / count         # (batch, d_state)
    pooled_c = (c_t * mask_f).sum(dim=1) / count         # (batch, d_state)

    return (
        pooled_delta.mean(dim=-1).tolist(),
        pooled_b.norm(dim=-1).tolist(),
        pooled_c.norm(dim=-1).tolist(),
    )


def _pool_vectors_batch(
    delta: torch.Tensor,
    b_t: torch.Tensor,
    c_t: torch.Tensor,
    sep_positions: list[int],
    seq_lengths: list[int],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Pool doc-span vectors for a batch; returns full vectors (not scalars).

    Unlike :func:`_pool_document_span_batch`, this function retains the full
    ``dt_rank`` / ``d_state`` feature dimension for later cache-based scoring.

    Args:
        delta: Shape ``(batch, seq_len, dt_rank)``.
        b_t:   Shape ``(batch, seq_len, d_state)``.
        c_t:   Shape ``(batch, seq_len, d_state)``.
        sep_positions: Separator index per sample.
        seq_lengths: Actual (non-padded) token count per sample.

    Returns:
        Tuple ``(pooled_delta, pooled_B, pooled_C, doc_span_lens)`` as float32
        numpy arrays of shapes ``(batch, dt_rank)``, ``(batch, d_state)``,
        ``(batch, d_state)``, and int32 ``(batch,)`` respectively.
    """
    batch_size, seq_len, _ = delta.shape
    mask = torch.zeros(batch_size, seq_len, dtype=torch.bool, device=delta.device)
    for i in range(batch_size):
        start = sep_positions[i] + 1
        end = int(seq_lengths[i])
        if start >= end:
            start = max(0, end - 1)
        mask[i, start:end] = True

    doc_span_lens = mask.sum(dim=1).cpu().numpy().astype(np.int32)  # (batch,)
    mask_f = mask.unsqueeze(-1).float()
    count = mask_f.sum(dim=1).clamp(min=1.0)
    pooled_delta = (delta * mask_f).sum(dim=1) / count  # (batch, dt_rank)
    pooled_b = (b_t * mask_f).sum(dim=1) / count        # (batch, d_state)
    pooled_c = (c_t * mask_f).sum(dim=1) / count        # (batch, d_state)

    return (
        pooled_delta.contiguous().detach().cpu().float().numpy(),
        pooled_b.contiguous().detach().cpu().float().numpy(),
        pooled_c.contiguous().detach().cpu().float().numpy(),
        doc_span_lens,
    )


def pool_document_span(
    delta: torch.Tensor,
    b_t: torch.Tensor,
    c_t: torch.Tensor,
    sep_pos: int,
) -> tuple[float, float, float]:
    """Mean-pool the selection matrices over document-span tokens and reduce to scalars.

    Only document tokens contribute: positions ``[sep_pos + 1 : seq_len]``. Query-span
    tokens (and the separator) are excluded, following the RankMamba input convention
    ``{query} <|endoftext|> {document}``.

    Args:
        delta: Δ_t of shape ``(batch, seq_len, dt_rank)``.
        b_t: B_t of shape ``(batch, seq_len, d_state)``.
        c_t: C_t of shape ``(batch, seq_len, d_state)``.
        sep_pos: Index of the ``<|endoftext|>`` separator in the sequence.

    Returns:
        Tuple ``(score_delta, score_B, score_C)``: the mean-pooled Δ scalar, and the L2
        norms of the mean-pooled B and C vectors. If the document span is empty (the
        separator is the final token), pooling falls back to the last token.
    """
    seq_len = delta.shape[1]
    start = sep_pos + 1
    if start >= seq_len:  # sep is the final token — the document span was fully truncated away
        start = max(0, seq_len - 1)  # fall back to the last token so the slice is never empty; an empty slice would produce NaN from .mean()
    span = slice(start, seq_len)

    pooled_delta = delta[:, span, :].mean(dim=1)  # mean over doc tokens -> (batch, dt_rank); collapses the sequence dimension, retaining the dt_rank feature axis
    pooled_b = b_t[:, span, :].mean(dim=1)  # mean over doc tokens -> (batch, d_state)
    pooled_c = c_t[:, span, :].mean(dim=1)  # mean over doc tokens -> (batch, d_state)

    score_delta = pooled_delta.mean().item()  # Δ_t has dt_rank dims; averaging across that axis collapses the rank dimension to a single scalar relevance signal (batch size is 1, so .mean() covers both batch and dt_rank)
    score_b = pooled_b.norm().item()  # B_t is a d_state-dimensional vector; L2 norm captures overall magnitude of the input-driven state-selection component, treating the vector as a single summary statistic
    score_c = pooled_c.norm().item()  # C_t is likewise a d_state vector; norm gives a scalar for the output-projection selection signal
    return score_delta, score_b, score_c


def _resolve_device(device: str | torch.device) -> torch.device:
    """Resolve ``"auto"`` to cuda-if-available, otherwise pass through to ``torch.device``."""
    if isinstance(device, torch.device):
        return device
    if device == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device)


def _default_layer_indices(num_layers: int) -> list[int]:
    """Return all layer indices [0, 1, ..., num_layers-1].

    Using all layers aggregates selectivity signal across the full depth of the model,
    avoiding any bias introduced by hand-picking early-, mid-, or late-layer bands.
    """
    return list(range(num_layers))


class MambaProjectionExtractor:
    """Extract per-document Δ_t / B_t / C_t relevance scores from a Mamba model.

    The extractor registers forward hooks on the ``x_proj`` linear of each selected
    Mamba block. A single forward pass is run with hooks attached; the hook on the
    deepest selected layer raises :class:`StopForwardException`, aborting the pass before
    any selective scan executes. The captured ``x_proj`` outputs are split into
    (Δ_t, B_t, C_t), pooled over document-span tokens, and averaged across the selected
    layers to produce three scalar relevance scores.

    The model is used purely in inference mode (``eval`` + ``no_grad``); no weights are
    updated. Matrix A (``A_log``) is never read — it is static and input-independent and
    therefore carries no per-document discriminative signal.

    References:
        Gu & Dao (2023); Ali, Zimerman & Wolf (2024).
    """

    def __init__(
        self,
        model: PreTrainedModel,
        tokenizer: PreTrainedTokenizerBase | None = None,
        *,
        layer_indices: list[int] | None = None,
        max_length: int = 512,
        separator: str = "<|endoftext|>",
        device: str | torch.device | None = None,
        batch_size: int = 1,
    ) -> None:
        """Initialize the extractor.

        Args:
            model: A ``MambaForCausalLM`` (HuggingFace, eager path).
            tokenizer: GPT-NeoX tokenizer; optional if only :meth:`score_input_ids` is
                used with an explicit ``sep_pos``.
            layer_indices: Blocks to hook; ``None`` -> all layers ``[0 .. num_layers-1]``.
            max_length: Truncation length for the ``{query} <sep> {document}`` string.
            separator: Separator string (``<|endoftext|>`` for GPT-NeoX).
            device: Target device; ``None`` infers from the model's parameters.
        """
        self.model = model
        self.tokenizer = tokenizer
        self.batch_size = batch_size
        self.max_length = max_length
        self.separator = separator
        self.device = (
            _resolve_device(device) if device is not None else next(model.parameters()).device
        )

        cfg = model.config
        time_step_rank = cfg.time_step_rank
        self.dt_rank = (
            math.ceil(cfg.hidden_size / 16) if time_step_rank == "auto" else int(time_step_rank)  # Mamba paper default: dt_rank = ceil(d_model/16), e.g. 370M model has hidden_size=1024 -> dt_rank=64; HF configs may store "auto" instead of resolving it at config creation time
        )
        self.d_state = int(cfg.state_size)
        self.num_layers = int(cfg.num_hidden_layers)
        self.layer_indices = (
            _default_layer_indices(self.num_layers)
            if layer_indices is None
            else list(layer_indices)
        )
        self.sep_token_id = tokenizer.eos_token_id if tokenizer is not None else None

        # Ensure the HF tokenizer can pad (required for batch tokenisation).
        if tokenizer is not None and hasattr(tokenizer, "pad_token") and tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token

        model.config.use_cache = False  # disables the HuggingFace KV-cache interface; irrelevant for Mamba's SSM recurrence (which uses a true hidden state, not a KV cache) but the HF MambaForCausalLM still honours this flag and some code paths check it
        model.eval()

    @classmethod
    def from_pretrained(
        cls,
        model_name: str,
        *,
        layer_indices: list[int] | None = None,
        max_length: int = 512,
        separator: str = "<|endoftext|>",
        device: str | torch.device = "auto",
        dtype: str = "float32",
        batch_size: int = 1,
    ) -> MambaProjectionExtractor:
        """Load a pretrained Mamba checkpoint on the eager path and wrap it.

        Args:
            model_name: HF id, e.g. ``"state-spaces/mamba-370m-hf"``.
            layer_indices: Blocks to hook; ``None`` -> all layers ``[0 .. num_layers-1]``.
            max_length: See :meth:`__init__`.
            separator: See :meth:`__init__`.
            device: ``"auto"`` / ``"cpu"`` / ``"cuda"`` / a ``torch.device``.
            dtype: A ``torch`` float dtype name, e.g. ``"float32"``.

        Returns:
            A configured :class:`MambaProjectionExtractor`.
        """
        from transformers import AutoTokenizer, MambaForCausalLM

        resolved_device = _resolve_device(device)
        torch_dtype = getattr(torch, dtype)
        model = MambaForCausalLM.from_pretrained(model_name, torch_dtype=torch_dtype)
        model.config.use_cache = False
        model.to(resolved_device)
        model.eval()
        tokenizer = AutoTokenizer.from_pretrained(model_name)
        return cls(
            model,
            tokenizer,
            layer_indices=layer_indices,
            max_length=max_length,
            separator=separator,
            device=resolved_device,
            batch_size=batch_size,
        )

    def reset_peak_memory(self) -> None:
        """Reset CUDA peak-memory tracking (no-op on CPU)."""
        if self.device.type == "cuda" and torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats(self.device)

    def peak_memory_mb(self) -> float:
        """Return peak CUDA memory allocated (MB) since the last reset; 0.0 on CPU.

        VRAM is a secondary contribution metric, reported alongside retrieval metrics.
        """
        if self.device.type == "cuda" and torch.cuda.is_available():
            return torch.cuda.max_memory_allocated(self.device) / 1e6
        return 0.0

    def tokenize(self, query: str, document: str) -> torch.Tensor:
        """Tokenize ``{query} <sep> {document}`` to ``input_ids`` of shape ``(1, L)``.

        Truncation is right-side (``max_length``), which trims the document tail and
        preserves the query (and separator) on the left.

        Args:
            query: Query text.
            document: Document/passage text.

        Returns:
            ``input_ids`` tensor of shape ``(1, L)``.

        Raises:
            ValueError: If no tokenizer was provided.
        """
        if self.tokenizer is None:
            raise ValueError("A tokenizer is required for tokenize()/score_pair().")
        text = f"{query} {self.separator} {document}"
        encoded = self.tokenizer(
            text, max_length=self.max_length, truncation=True, return_tensors="pt"
        )
        return encoded["input_ids"]

    def tokenize_batch(
        self, query: str, documents: list[str]
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Tokenize multiple ``(query, doc)`` pairs with right-padding.

        Args:
            query: Query text (shared across all documents).
            documents: Document texts.

        Returns:
            Tuple ``(input_ids, attention_mask)`` both of shape ``(len(documents), L_max)``.
        """
        if self.tokenizer is None:
            raise ValueError("A tokenizer is required for tokenize_batch().")
        texts = [f"{query} {self.separator} {doc}" for doc in documents]
        encoded = self.tokenizer(
            texts,
            max_length=self.max_length,
            truncation=True,
            padding=True,
            return_tensors="pt",
        )
        return encoded["input_ids"], encoded["attention_mask"]

    def _find_sep(self, input_ids: torch.Tensor) -> int:
        """Return the index of the first separator token in row 0 of ``input_ids``."""
        if self.sep_token_id is None:
            raise ValueError("No separator token id; pass sep_pos explicitly.")
        positions = (input_ids[0] == self.sep_token_id).nonzero(as_tuple=True)[0]
        if positions.numel() == 0:
            raise ValueError("Separator token <|endoftext|> not found in input_ids.")
        return int(positions[0].item())

    def _find_sep_batch(self, input_ids: torch.Tensor) -> list[int]:
        """Return the first separator position per row in a batched ``input_ids``."""
        if self.sep_token_id is None:
            raise ValueError("No separator token id; pass sep_pos explicitly.")
        sep_positions = []
        for i in range(input_ids.shape[0]):
            positions = (input_ids[i] == self.sep_token_id).nonzero(as_tuple=True)[0]
            if positions.numel() == 0:
                raise ValueError(f"Separator token not found in input_ids row {i}.")
            sep_positions.append(int(positions[0].item()))
        return sep_positions

    @torch.no_grad()
    def _capture(self, input_ids: torch.Tensor) -> dict[int, torch.Tensor]:
        """Run the forward pass with hooks and return captured ``x_proj`` outputs.

        The forward pass is aborted via :class:`StopForwardException` once the deepest
        selected layer's ``x_proj`` has fired, so the selective scan never runs.

        Args:
            input_ids: Tensor of shape ``(1, L)`` already on ``self.device``.

        Returns:
            Dict mapping each selected layer index to its captured ``x_proj`` output of
            shape ``(1, L, dt_rank + 2 * d_state)``.

        Raises:
            RuntimeError: If no hook fired (indicates a fused/fast path was taken instead
                of the eager path).
        """
        storage: dict[int, torch.Tensor] = {}
        handles = []
        deepest = max(self.layer_indices)  # only the numerically highest layer index raises StopForwardException; shallower hooks capture and return normally so their outputs reach storage before the abort
        for idx in self.layer_indices:  # register one hook per selected layer; hooks for earlier layers capture silently (raise_after=False), the deepest hook captures then aborts (raise_after=True)
            x_proj = self.model.backbone.layers[idx].mixer.x_proj
            handle = x_proj.register_forward_hook(
                _make_capture_hook(storage, idx, raise_after=(idx == deepest))  # only the deepest layer's hook raises; this way all selected layers up to and including the deepest have their x_proj outputs captured before the exception unwinds the call stack
            )
            handles.append(handle)
        try:
            self.model(input_ids, use_cache=False)
        except StopForwardException:
            pass  # expected abort path — StopForwardException is intentionally raised by the deepest hook to prevent the selective scan from executing; catching it here is the normal success case
        finally:
            for handle in handles:
                handle.remove()  # hooks must always be deregistered, even if an unexpected exception escapes the try block; leaving hooks attached would corrupt subsequent forward passes on the same model

        if not storage:  # guard: if the fused mamba-ssm / causal-conv1d kernel path is active, x_proj is replaced by a fused op and the hook never fires, leaving storage empty
            raise RuntimeError(
                "x_proj hook never fired. Ensure the eager path is used "
                "(no mamba-ssm / causal-conv1d fused kernels; e.g. run on CPU)."
            )
        return storage

    @torch.no_grad()
    def score_input_ids(
        self, input_ids: torch.Tensor, sep_pos: int | None = None
    ) -> dict[str, float]:
        """Score a single pre-tokenized pair, returning per-matrix relevance scores.

        Args:
            input_ids: Tensor of shape ``(1, L)`` or ``(L,)``.
            sep_pos: Separator index; if ``None``, located via the tokenizer's eos id.

        Returns:
            Dict ``{"delta": float, "B": float, "C": float}`` averaged over the selected
            layers.
        """
        if input_ids.dim() == 1:
            input_ids = input_ids.unsqueeze(0)
        input_ids = input_ids.to(self.device)
        if sep_pos is None:
            sep_pos = self._find_sep(input_ids)

        storage = self._capture(input_ids)

        delta_scores, b_scores, c_scores = [], [], []
        for idx in self.layer_indices:
            delta, b_t, c_t = split_x_proj(storage[idx], self.dt_rank, self.d_state)
            s_delta, s_b, s_c = pool_document_span(delta, b_t, c_t, sep_pos)
            delta_scores.append(s_delta)
            b_scores.append(s_b)
            c_scores.append(s_c)

        n = len(self.layer_indices)
        return {
            "delta": sum(delta_scores) / n,  # arithmetic mean across layers — equal weighting treats every selected block as an equally informative signal source; no learned fusion weights are needed (training-free design)
            "B": sum(b_scores) / n,  # same equal-weight average for B_t norms across layers
            "C": sum(c_scores) / n,  # same equal-weight average for C_t norms across layers
        }

    @torch.no_grad()
    def score_batch(self, query: str, documents: list[str]) -> list[dict[str, float]]:
        """Score a batch of documents against ``query`` in a single forward pass.

        Args:
            query: Query text (shared across all documents in the batch).
            documents: Document texts to score.

        Returns:
            List of ``{"delta": float, "B": float, "C": float}`` dicts, one per document,
            in the same order as ``documents``.
        """
        input_ids, attention_mask = self.tokenize_batch(query, documents)
        input_ids = input_ids.to(self.device)
        attention_mask = attention_mask.to(self.device)

        sep_positions = self._find_sep_batch(input_ids)
        seq_lengths = attention_mask.sum(dim=1).tolist()

        storage = self._capture(input_ids)

        n = len(self.layer_indices)
        batch_n = len(documents)
        delta_sums = [0.0] * batch_n
        b_sums = [0.0] * batch_n
        c_sums = [0.0] * batch_n

        for idx in self.layer_indices:
            delta, b_t, c_t = split_x_proj(storage[idx], self.dt_rank, self.d_state)
            s_deltas, s_bs, s_cs = _pool_document_span_batch(
                delta, b_t, c_t, sep_positions, [int(l) for l in seq_lengths]
            )
            for i in range(batch_n):
                delta_sums[i] += s_deltas[i]
                b_sums[i] += s_bs[i]
                c_sums[i] += s_cs[i]

        return [
            {"delta": delta_sums[i] / n, "B": b_sums[i] / n, "C": c_sums[i] / n}
            for i in range(batch_n)
        ]

    def score_pair(self, query: str, document: str) -> dict[str, float]:
        """Tokenize and score a ``(query, document)`` pair.

        Args:
            query: Query text.
            document: Document/passage text.

        Returns:
            Dict ``{"delta": float, "B": float, "C": float}``.
        """
        return self.score_batch(query, [document])[0]

    @torch.no_grad()
    def extract_vectors_batch(
        self,
        query: str,
        documents: list[str],
        pool_mode: str = "mean",
    ) -> list[dict]:
        """Extract per-layer pooled vectors for a batch of documents.

        Captures the full ``(n_layers, dt_rank)`` / ``(n_layers, d_state)`` arrays
        instead of collapsing to scalars, enabling post-hoc scoring experiments from a
        cache without re-running the model.

        Args:
            query: Query text (shared across all documents).
            documents: Document texts.
            pool_mode: ``"mean"`` (default) pools over the document span.
                ``"per_token"`` is reserved for a later session and raises
                :exc:`NotImplementedError` if requested.

        Returns:
            List of dicts, one per document, each containing:
              ``"pooled_delta"``: float32 ndarray ``(n_layers, dt_rank)``
              ``"pooled_B"``:     float32 ndarray ``(n_layers, d_state)``
              ``"pooled_C"``:     float32 ndarray ``(n_layers, d_state)``
              ``"doc_span_len"``: int — number of doc-span tokens pooled
        """
        if pool_mode != "mean":
            raise NotImplementedError(
                "pool_mode='per_token' is reserved for a later session. "
                "Only pool_mode='mean' is implemented."
            )
        input_ids, attention_mask = self.tokenize_batch(query, documents)
        input_ids = input_ids.to(self.device)
        attention_mask = attention_mask.to(self.device)

        sep_positions = self._find_sep_batch(input_ids)
        seq_lengths = attention_mask.sum(dim=1).tolist()

        storage = self._capture(input_ids)

        batch_n = len(documents)
        delta_per_layer: list[np.ndarray] = []
        b_per_layer: list[np.ndarray] = []
        c_per_layer: list[np.ndarray] = []
        doc_span_lens: np.ndarray | None = None

        for idx in self.layer_indices:
            delta, b_t, c_t = split_x_proj(storage[idx], self.dt_rank, self.d_state)
            pd, pb, pc, lens = _pool_vectors_batch(
                delta, b_t, c_t, sep_positions, [int(l) for l in seq_lengths]
            )
            delta_per_layer.append(pd)   # (batch, dt_rank)
            b_per_layer.append(pb)       # (batch, d_state)
            c_per_layer.append(pc)       # (batch, d_state)
            if doc_span_lens is None:
                doc_span_lens = lens

        # Stack list of (batch, dim) arrays along new axis 1 -> (batch, n_layers, dim)
        pooled_delta = np.stack(delta_per_layer, axis=1)  # (batch, n_layers, dt_rank)
        pooled_B = np.stack(b_per_layer, axis=1)          # (batch, n_layers, d_state)
        pooled_C = np.stack(c_per_layer, axis=1)          # (batch, n_layers, d_state)

        return [
            {
                "pooled_delta": pooled_delta[i],
                "pooled_B": pooled_B[i],
                "pooled_C": pooled_C[i],
                "doc_span_len": int(doc_span_lens[i]),
            }
            for i in range(batch_n)
        ]
