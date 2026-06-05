"""Unit tests for MambaProjectionExtractor.

Uses a tiny, randomly-initialized ``MambaForCausalLM`` built from a config (no download),
so the tests are fast and fully offline. The key architectural guarantee — that the
selective scan / hidden state ``h_t`` never runs — is verified by spying on the next
operation after ``x_proj`` (``dt_proj``, the first discretization step) and asserting it
is never called.
"""

from __future__ import annotations

import math

import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")

from transformers import MambaConfig, MambaForCausalLM  # noqa: E402

from mamba_reranker.extractor import (  # noqa: E402
    MambaProjectionExtractor,
    StopForwardException,
    split_x_proj,
)

HIDDEN = 64
N_LAYERS = 6
D_STATE = 16
DT_RANK = math.ceil(HIDDEN / 16)  # 4


@pytest.fixture
def tiny_model():
    torch.manual_seed(42)
    config = MambaConfig(
        vocab_size=128,
        hidden_size=HIDDEN,
        num_hidden_layers=N_LAYERS,
        state_size=D_STATE,
        expand=2,
        conv_kernel=4,
    )
    model = MambaForCausalLM(config)
    model.eval()
    return model


@pytest.fixture
def input_ids():
    # query tokens, separator (id 0), document tokens. sep_pos = 3.
    return torch.tensor([[5, 6, 7, 0, 8, 9, 10, 11]], dtype=torch.long)


def test_default_layer_selection(tiny_model):
    extractor = MambaProjectionExtractor(tiny_model, device="cpu")
    # [n//3, n//2, 2n//3] for n=6 -> [2, 3, 4].
    assert extractor.layer_indices == [2, 3, 4]
    assert extractor.dt_rank == DT_RANK
    assert extractor.d_state == D_STATE


def test_reads_dt_rank_and_d_state_from_config(tiny_model):
    extractor = MambaProjectionExtractor(tiny_model, device="cpu")
    assert extractor.dt_rank == tiny_model.config.time_step_rank
    assert extractor.d_state == tiny_model.config.state_size


def test_hook_fires_and_captures_correct_shape(tiny_model, input_ids):
    extractor = MambaProjectionExtractor(tiny_model, layer_indices=[2, 3], device="cpu")
    storage = extractor._capture(input_ids)
    assert set(storage) == {2, 3}
    for captured in storage.values():
        # (batch, seq_len, dt_rank + 2 * d_state)
        assert captured.shape == (1, input_ids.shape[1], DT_RANK + 2 * D_STATE)


def test_selective_scan_never_runs(tiny_model, input_ids):
    """With layer 0 hooked, the forward pass aborts before ANY scan/discretization.

    dt_proj is the first operation after the x_proj split in Mamba's eager forward, so
    if no layer's dt_proj is ever called, the hidden state h_t is never computed.
    """
    extractor = MambaProjectionExtractor(tiny_model, layer_indices=[0], device="cpu")

    calls = {"dt_proj": 0}
    for layer in tiny_model.backbone.layers:
        original = layer.mixer.dt_proj.forward

        def spy(*args, _orig=original, **kwargs):
            calls["dt_proj"] += 1
            return _orig(*args, **kwargs)

        layer.mixer.dt_proj.forward = spy

    extractor.score_input_ids(input_ids, sep_pos=3)
    assert calls["dt_proj"] == 0


def test_fast_path_scan_fn_never_called(tiny_model, input_ids, monkeypatch):
    """Monkeypatch the fused selective-scan function and assert it is never invoked."""
    import transformers.models.mamba.modeling_mamba as modeling

    sentinel = {"called": 0}

    def fake_scan(*args, **kwargs):  # pragma: no cover - must never run
        sentinel["called"] += 1
        raise AssertionError("selective scan must not run")

    monkeypatch.setattr(modeling, "selective_scan_fn", fake_scan, raising=False)
    monkeypatch.setattr(modeling, "mamba_inner_fn", fake_scan, raising=False)

    extractor = MambaProjectionExtractor(tiny_model, layer_indices=[2, 3, 4], device="cpu")
    extractor.score_input_ids(input_ids, sep_pos=3)
    assert sentinel["called"] == 0


def test_stop_forward_exception_is_raised_by_hook(tiny_model, input_ids):
    from mamba_reranker.extractor import _make_capture_hook

    store: dict[int, torch.Tensor] = {}
    handle = tiny_model.backbone.layers[0].mixer.x_proj.register_forward_hook(
        _make_capture_hook(store, 0, raise_after=True)
    )
    try:
        with pytest.raises(StopForwardException):
            tiny_model(input_ids, use_cache=False)
    finally:
        handle.remove()
    assert 0 in store


def test_scores_are_finite_and_norms_nonnegative(tiny_model, input_ids):
    extractor = MambaProjectionExtractor(tiny_model, device="cpu")
    scores = extractor.score_input_ids(input_ids, sep_pos=3)
    assert set(scores) == {"delta", "B", "C"}
    assert all(math.isfinite(v) for v in scores.values())
    assert scores["B"] >= 0.0
    assert scores["C"] >= 0.0


def test_softplus_makes_delta_positive(tiny_model, input_ids):
    extractor = MambaProjectionExtractor(tiny_model, layer_indices=[2], device="cpu")
    storage = extractor._capture(input_ids)
    delta, _b, _c = split_x_proj(storage[2], extractor.dt_rank, extractor.d_state)
    assert torch.all(delta >= 0)
