"""Tests for the linear-probe diagnostic (docs/spec_lienar_probe_diagnostic.md §7).

Step 1 (this file, growing in plan execution order §7) pins the extraction guarantees that
make the probe a *diagnostic* rather than a small reranker:

  * ``test_h_is_postnorm_at_latim_index`` — the load-bearing §4a guard: ``h`` is
    ``layer.norm(hidden_states[ℓ])[0, doc].mean(0)``, NOT raw ``hidden_states[ℓ]`` and NOT
    ``hidden_states[ℓ+1]`` (post-norm + index convention; guards the off-by-one trap).
  * ``test_extract_does_not_route_through_latim_scorer`` — §0.1 non-regression: extraction
    uses the capture path once per pair and never the LaTIM decomposition.
  * ``test_extract_query_features_alignment`` — doc order preserved, shapes ``(n_docs, d)``.
  * cache round-trip + config-keyed staleness (review C4).

Uses the tiny synthetic ``MambaForCausalLM`` + ``SmokeTokenizer`` pattern from
``tests/test_attonly.py`` so no model/corpus download is needed.
"""

from __future__ import annotations

from unittest import mock

import numpy as np
import torch
from transformers import MambaConfig, MambaForCausalLM

from latim.capture import capture_hidden_states, span_indices, tokenize_pair
from probe.features import (
    EXTRACTION_LAYERS,
    ExtractionConfig,
    default_config,
    extract_pair_features,
    extract_query_features,
    feature_cache_path,
    load_query_features,
    save_query_features,
)
from scripts._common import SmokeTokenizer

SEED = 0
D_MODEL = 32
LAYERS = [0, 1, 2]


def _model() -> MambaForCausalLM:
    torch.manual_seed(SEED)
    config = MambaConfig(
        vocab_size=64,
        hidden_size=D_MODEL,
        num_hidden_layers=3,
        state_size=8,
        expand=2,
        conv_kernel=4,
    )
    m = MambaForCausalLM(config)
    m.config.use_cache = False
    m.eval()
    return m


def _tokenizer() -> SmokeTokenizer:
    return SmokeTokenizer(vocab_size=64)


QUERY = "what is a fox"
DOC = "the quick brown fox jumps"


# ---------------------------------------------------------------------------
# §4a load-bearing guard: post-norm representation at the LaTIM ℓ-index.
# ---------------------------------------------------------------------------


def test_h_is_postnorm_at_latim_index() -> None:
    model = _model()
    tok = _tokenizer()

    feats = extract_pair_features(model, tok, QUERY, DOC, LAYERS, max_length=64)

    # Rebuild the exact reference the spec pins (rerank.py:110 normalization + doc-span mean).
    input_ids = tokenize_pair(tok, QUERY, DOC, max_length=64, document_first=False)
    spans = span_indices(input_ids, tok.eos_token_id)
    hs = capture_hidden_states(model, input_ids)
    doc = torch.tensor(spans.doc, dtype=torch.long)

    for ell in LAYERS:
        layer = model.backbone.layers[ell]
        nhs = layer.norm(hs[ell].to(layer.norm.weight.dtype))
        expected = nhs[0].index_select(0, doc).float().mean(0)
        assert torch.allclose(feats[ell], expected, atol=1e-6), f"layer {ell} not post-norm"

        # NOT the raw (pre-norm) hidden state mean — would confound H1 with scale drift (§4a.1).
        raw = hs[ell][0].index_select(0, doc).float().mean(0)
        assert not torch.allclose(feats[ell], raw, atol=1e-5), f"layer {ell} used raw pre-norm"

        # NOT hidden_states[ℓ+1] (the off-by-one vs the LaTIM τ convention, §4a.2).
        if ell + 1 < len(hs):
            nhs_next = layer.norm(hs[ell + 1].to(layer.norm.weight.dtype))
            off_by_one = nhs_next[0].index_select(0, doc).float().mean(0)
            assert not torch.allclose(feats[ell], off_by_one, atol=1e-5), (
                f"layer {ell} read hidden_states[ℓ+1] (off-by-one)"
            )


# ---------------------------------------------------------------------------
# §0.1 non-regression: extraction never routes through the LaTIM scorer.
# ---------------------------------------------------------------------------


def test_extract_does_not_route_through_latim_scorer() -> None:
    model = _model()
    tok = _tokenizer()

    # One forward pass per pair (capture path), and the decomposition is never invoked.
    with mock.patch(
        "probe.features.capture_hidden_states", wraps=capture_hidden_states
    ) as spy_capture, mock.patch("latim.rerank.latim_layer_scores") as spy_scorer, mock.patch(
        "latim.decompose.compute_ABC"
    ) as spy_decomp:
        extract_pair_features(model, tok, QUERY, DOC, LAYERS, max_length=64)

    assert spy_capture.call_count == 1
    spy_scorer.assert_not_called()
    spy_decomp.assert_not_called()


# ---------------------------------------------------------------------------
# Query-pool extraction: order preserved, shapes correct.
# ---------------------------------------------------------------------------


def test_extract_query_features_alignment() -> None:
    model = _model()
    tok = _tokenizer()
    candidates = [
        ("d1", "the quick brown fox"),
        ("d2", "lorem ipsum dolor sit"),
        ("d3", "completely different text here"),
    ]

    doc_ids, feats = extract_query_features(model, tok, QUERY, candidates, LAYERS, max_length=64)

    assert doc_ids == ["d1", "d2", "d3"]  # candidate order preserved
    for ell in LAYERS:
        assert feats[ell].shape == (3, D_MODEL)
        assert feats[ell].dtype == np.float32

    # Row i of the pool features equals the single-pair extraction for candidate i.
    single = extract_pair_features(model, tok, QUERY, "lorem ipsum dolor sit", LAYERS, max_length=64)
    for ell in LAYERS:
        assert np.allclose(feats[ell][1], single[ell].numpy(), atol=1e-6)


# ---------------------------------------------------------------------------
# Feature cache: round-trip + config-keyed staleness (review C4).
# ---------------------------------------------------------------------------


def test_feature_cache_roundtrip(tmp_path) -> None:
    cfg = default_config(max_length=64, model_name="synthetic-test")
    doc_ids = ["a", "b"]
    feats = {ell: np.random.randn(2, D_MODEL).astype(np.float32) for ell in cfg.layers}

    path = feature_cache_path(tmp_path, "q1")
    save_query_features(path, doc_ids, feats, cfg)

    loaded = load_query_features(path, cfg)
    assert loaded is not None
    got_ids, got_feats = loaded
    assert got_ids == doc_ids
    for ell in cfg.layers:
        assert np.array_equal(got_feats[ell], feats[ell])


def test_feature_cache_stale_config_returns_none(tmp_path) -> None:
    cfg = default_config(max_length=64, model_name="synthetic-test")
    doc_ids = ["a", "b"]
    feats = {ell: np.random.randn(2, D_MODEL).astype(np.float32) for ell in cfg.layers}
    path = feature_cache_path(tmp_path, "q1")
    save_query_features(path, doc_ids, feats, cfg)

    # A different extraction config (here: max_length) must invalidate the cache, not reuse it.
    stale_cfg = default_config(max_length=128, model_name="synthetic-test")
    assert load_query_features(path, stale_cfg) is None
    # Missing file → None as well.
    assert load_query_features(feature_cache_path(tmp_path, "absent"), cfg) is None


def test_extraction_layers_pinned() -> None:
    # The pre-declared set (spec §4a) is fixed; a regression here is a layer cherry-pick.
    assert EXTRACTION_LAYERS == (7, 16, 31, 40)
    assert default_config().layers == (7, 16, 31, 40)
    assert default_config().post_norm is True
    assert default_config().pooling == "doc_mean"


def test_extraction_config_json_roundtrip() -> None:
    cfg = ExtractionConfig(
        layers=(7, 16, 31, 40), post_norm=True, pooling="doc_mean",
        max_length=512, model_name="state-spaces/mamba-370m-hf",
    )
    assert ExtractionConfig.from_json(cfg.to_json()) == cfg


# ===========================================================================
# Step 2 (plan §7): probe + CV guards.
# ===========================================================================

import torch.nn as nn

from probe.cv import L2_GRID, cross_validate, query_level_folds, select_l2
from probe.linear_probe import (
    LinearProbe,
    QueryData,
    StandardScaler,
    build_pairs,
    freeze_backbone,
    heldout_pairwise_loss,
    make_optimizer,
    train_probe,
)


def _synthetic_queries(
    n_queries: int = 12, n_docs: int = 8, d: int = D_MODEL, *, seed: int = 0, signal: bool = True
) -> dict[str, QueryData]:
    """Synthetic per-query features/labels (no model). With ``signal``, a fixed direction is
    linearly informative so a probe can actually learn — used for CV smoke / overfit tests."""
    rng = np.random.default_rng(seed)
    direction = rng.standard_normal(d).astype(np.float32)
    queries: dict[str, QueryData] = {}
    for qi in range(n_queries):
        X = rng.standard_normal((n_docs, d)).astype(np.float32)
        labels = np.zeros(n_docs, dtype=int)
        labels[: n_docs // 2] = 1  # half relevant
        if signal:
            X[labels == 1] += 1.5 * direction  # plant a linearly-readable relevance direction
        qid = f"q{qi}"
        queries[qid] = QueryData(
            qid=qid, doc_ids=[f"{qid}_d{j}" for j in range(n_docs)], features=X, labels=labels
        )
    return queries


# ---- §3.2: the probe is exactly one Linear(d_model, 1) (load-bearing). ----


def test_probe_is_linear() -> None:
    probe = LinearProbe(D_MODEL)
    children = list(probe.named_children())
    assert len(children) == 1 and children[0][0] == "linear"
    assert isinstance(probe.linear, nn.Linear)
    assert probe.linear.in_features == D_MODEL and probe.linear.out_features == 1
    # No activation / hidden layer / normalization anywhere in the module tree.
    allowed = (LinearProbe, nn.Linear)
    for m in probe.modules():
        assert isinstance(m, allowed), f"non-linear module in probe: {type(m).__name__}"
    # Exactly two parameter tensors: weight (1, d) and bias (1,).
    params = list(probe.parameters())
    assert len(params) == 2
    assert params[0].shape == (1, D_MODEL) and params[1].shape == (1,)


# ---- §3.1 / review C2: optimizer carries ONLY the probe params; backbone frozen. ----


def test_backbone_frozen() -> None:
    model = _model()
    freeze_backbone(model)
    assert all(not p.requires_grad for p in model.backbone.parameters())

    probe = LinearProbe(D_MODEL)
    opt = make_optimizer(probe, lr=1e-2, l2=1e-2)
    opt_param_ids = {id(p) for group in opt.param_groups for p in group["params"]}
    probe_param_ids = {id(p) for p in probe.parameters()}
    assert opt_param_ids == probe_param_ids  # nothing but the probe's two tensors
    backbone_ids = {id(p) for p in model.backbone.parameters()}
    assert opt_param_ids.isdisjoint(backbone_ids)  # no backbone tensor in any param group


# ---- §4b / review C3: per-query pair normalization. ----


def test_per_query_pair_normalization() -> None:
    # Two queries with very different pair counts but identical score geometry must each
    # contribute weight 1 — so the combined loss equals each query's own per-query loss.
    probe = LinearProbe(D_MODEL)
    rng = np.random.default_rng(1)
    small = torch.from_numpy(rng.standard_normal((3, D_MODEL)).astype(np.float32))
    big = torch.from_numpy(rng.standard_normal((20, D_MODEL)).astype(np.float32))

    from probe.linear_probe import _per_query_loss, pairwise_loss

    pairs_small = torch.from_numpy(build_pairs(np.array([1, 1, 0, 0, 0])[:3]))  # within 3 docs
    pairs_big = torch.from_numpy(build_pairs(np.r_[np.ones(10), np.zeros(10)].astype(int)))
    assert pairs_big.shape[0] > pairs_small.shape[0]  # big query has many more pairs

    combined = pairwise_loss(probe, [small, big], [pairs_small, pairs_big])
    l_small = _per_query_loss(probe(small), pairs_small)
    l_big = _per_query_loss(probe(big), pairs_big)
    # Combined is the unweighted mean of the two per-query losses (each weight 1), NOT
    # pair-count-weighted — otherwise the 190-pair query would dominate.
    assert torch.allclose(combined, 0.5 * (l_small + l_big), atol=1e-6)


def test_fit_prepared_matches_train_probe() -> None:
    # The scaler-caching optimization must be bit-identical: prepare once + fit_prepared per L2
    # equals a fresh train_probe per L2 (same seed → same init, deterministic scaler).
    from probe.linear_probe import fit_prepared, prepare_training

    queries = list(_synthetic_queries(n_queries=8, n_docs=8, seed=7).values())
    prepared = prepare_training(queries, "cpu")
    for l2 in (1e-2, 1.0, 10.0):
        reused = fit_prepared(prepared, l2=l2, epochs=50, seed=0)
        fresh = train_probe(queries, l2=l2, epochs=50, seed=0)
        assert np.allclose(reused.weight, fresh.weight, atol=1e-6)
        assert abs(reused.bias - fresh.bias) < 1e-6
        # Scaler is shared/identical (train-fold fit is deterministic).
        assert np.array_equal(reused.scaler.mean, fresh.scaler.mean)


def test_fit_prepared_grid_matches_sequential() -> None:
    # Batched-L2: one batched fit over the grid == G separate fit_prepared calls (bit-identical
    # up to FP: same init, coupled-L2 penalty == Adam weight_decay).
    from probe.linear_probe import fit_prepared, fit_prepared_grid, prepare_training

    queries = list(_synthetic_queries(n_queries=8, n_docs=8, seed=11).values())
    prepared = prepare_training(queries, "cpu")
    grid = (1e-2, 1.0, 10.0, 100.0)

    batched = fit_prepared_grid(prepared, grid, epochs=80, seed=0)
    for l2, bp in zip(grid, batched):
        seq = fit_prepared(prepared, l2=l2, epochs=80, seed=0)
        assert np.allclose(bp.weight, seq.weight, atol=1e-5), f"weight mismatch at l2={l2}"
        assert abs(bp.bias - seq.bias) < 1e-5


def test_select_l2_unchanged_by_caching() -> None:
    # Nested-CV λ selection is unaffected by the prep-reuse refactor (regression guard).
    queries = list(_synthetic_queries(n_queries=12, n_docs=8, seed=3, signal=True).values())
    best_l2, mean_loss = select_l2(queries, l2_grid=(1e-2, 1.0, 10.0), inner_folds=3, epochs=40)
    assert best_l2 in (1e-2, 1.0, 10.0)
    assert set(mean_loss) == {1e-2, 1.0, 10.0}


def test_build_pairs_graded() -> None:
    # Graded: every strictly-higher grade outranks every lower grade (2>1, 2>0, 1>0).
    pairs = build_pairs(np.array([2, 1, 0]))
    got = {tuple(p) for p in pairs.tolist()}
    assert got == {(0, 1), (0, 2), (1, 2)}
    assert build_pairs(np.array([1, 1, 1])).shape == (0, 2)  # no contrast → no pairs


# ---- §4c: query-level splits, no doc leak. ----


def test_query_level_split_no_doc_leak() -> None:
    queries = _synthetic_queries(n_queries=10, n_docs=5)
    folds = query_level_folds(list(queries), n_folds=5, seed=0)
    assert len(folds) == 5
    covered: set[str] = set()
    for train_qids, test_qids in folds:
        assert set(train_qids).isdisjoint(test_qids)  # qid-level disjoint
        # No doc_id appears on both sides (guaranteed by qid-level splitting; assert it).
        train_docs = {d for q in train_qids for d in queries[q].doc_ids}
        test_docs = {d for q in test_qids for d in queries[q].doc_ids}
        assert train_docs.isdisjoint(test_docs)
        covered |= set(test_qids)
    assert covered == set(queries)  # every query held out exactly once


# ---- §4b / review C3: scaler fit on train rows only. ----


def test_scaler_fit_on_train_only() -> None:
    rng = np.random.default_rng(2)
    train = rng.standard_normal((30, D_MODEL)).astype(np.float32)
    test = rng.standard_normal((30, D_MODEL)).astype(np.float32) + 5.0  # very different stats

    scaler = StandardScaler.fit(train)
    # Scaler statistics come from train only — adding test must not change them.
    assert np.allclose(scaler.mean, train.mean(axis=0), atol=1e-5)
    pooled = StandardScaler.fit(np.vstack([train, test]))
    assert not np.allclose(scaler.mean, pooled.mean, atol=1e-3)  # would differ if pooled


# ---- review C1: nested CV selects λ on inner-held-out LOSS, not NDCG@10. ----


def test_regularisation_selected_in_nested_cv_only() -> None:
    queries = list(_synthetic_queries(n_queries=12, n_docs=8, seed=3).values())
    test_qids = {"q0", "q1"}  # pretend these are the outer held-out fold
    train = [q for q in queries if q.qid not in test_qids]

    # select_l2 only ever sees the training queries; assert the held-out qids never enter it.
    # Training data now enters via prepare_training (prep is reused across the L2 grid).
    seen: set[str] = set()

    import probe.cv as cv_mod

    orig = cv_mod.prepare_training

    def _spy(tr, device="cpu"):
        seen.update(q.qid for q in tr)
        return orig(tr, device)

    with mock.patch.object(cv_mod, "prepare_training", side_effect=_spy):
        best_l2, inner_loss = select_l2(train, l2_grid=(1e-2, 1.0), inner_folds=3, epochs=30)

    assert best_l2 in (1e-2, 1.0)
    assert set(inner_loss) == {1e-2, 1.0}  # one mean-loss per candidate λ
    assert seen.isdisjoint(test_qids)  # λ selection never trained on held-out queries
    assert seen and seen <= {q.qid for q in train}


def test_l2_grid_widened() -> None:
    assert L2_GRID == (1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0)  # review C5


def test_stratified_folds_balanced_and_valid() -> None:
    from probe.cv import query_level_folds_stratified

    qids = [f"q{i}" for i in range(20)]
    strat = {q: float(i) for i, q in enumerate(qids)}  # strictly increasing rankability
    folds = query_level_folds_stratified(qids, strat, n_folds=5, seed=0)

    # Valid query-level partition: disjoint, covers every qid once.
    covered = [q for _train, test in folds for q in test]
    assert sorted(covered) == sorted(qids)
    for train, test in folds:
        assert set(train).isdisjoint(test)

    # Balanced: each fold's mean strat value is close to the global mean (round-robin spread),
    # whereas a clumped split would have wildly different per-fold means.
    global_mean = np.mean(list(strat.values()))  # 9.5
    fold_means = [np.mean([strat[q] for q in test]) for _train, test in folds]
    # Round-robin keeps every fold mean within ~2 of global; a clumped split would deviate ~8.
    assert all(abs(fm - global_mean) <= 2.0 for fm in fold_means)


def test_outer_folds_override() -> None:
    # cross_validate honours a precomputed outer-fold partition.
    from probe.cv import cross_validate

    queries = _synthetic_queries(n_queries=10, n_docs=8, seed=8, signal=True)
    custom = [(["q2", "q3", "q4", "q5", "q6", "q7", "q8", "q9"], ["q0", "q1"]),
              (["q0", "q1", "q4", "q5", "q6", "q7", "q8", "q9"], ["q2", "q3"])]
    cv = cross_validate(queries, layer=7, l2_grid=(1e-2, 1.0), inner_folds=3, epochs=30,
                        outer_folds=custom)
    assert len(cv.folds) == 2
    assert cv.folds[0].test_qids == ["q0", "q1"]
    assert cv.folds[1].test_qids == ["q2", "q3"]


# ---- End-to-end CV smoke: a learnable signal trains; loss is reported. ----


def test_cross_validate_smoke() -> None:
    queries = _synthetic_queries(n_queries=10, n_docs=8, seed=4, signal=True)
    result = cross_validate(
        queries, layer=7, n_folds=5, l2_grid=(1e-2, 1.0), inner_folds=3, epochs=60
    )
    assert result.layer == 7 and len(result.folds) == 5
    for fold in result.folds:
        assert fold.l2_selected in (1e-2, 1.0)
        # Held-out scores cover exactly that fold's test queries.
        assert set(fold.heldout_scores) == set(fold.test_qids)
        assert fold.train_loss == fold.train_loss  # not NaN

    # With a planted linear signal the probe should rank relevant docs above non-relevant on
    # held out — held-out loss should beat a zero-weight (chance) probe's log(2) ≈ 0.693.
    mean_heldout = np.nanmean([f.heldout_loss for f in result.folds])
    assert mean_heldout < 0.693


# ===========================================================================
# Step 3 (plan §7): driver report — verdict logic + floors guard (offline).
# ===========================================================================

from scripts.run_probe_dl19 import (  # noqa: E402
    BM25_NDCG10,
    DOC_ID_RANDOM_NDCG10,
    FLOORS,
    LATIM_L7_NDCG10,
    build_report,
    probe_verdict,
    summarize_layer,
)


def test_probe_verdict_thresholds() -> None:
    # H1: floor-level held-out, no train/held-out loss gap (learned readout also fails).
    assert probe_verdict(LATIM_L7_NDCG10, train_loss=0.69, heldout_loss=0.69).startswith("H1")
    # Overfitting: low train loss but big held-out loss gap, floor-level NDCG.
    assert "OVERFITTING" in probe_verdict(0.07, train_loss=0.05, heldout_loss=0.65)
    # H3: held-out approaches BM25.
    assert probe_verdict(0.45, train_loss=0.2, heldout_loss=0.25).startswith("H3")
    # Partial: clearly above LaTIM, well below BM25.
    assert probe_verdict(0.20, train_loss=0.2, heldout_loss=0.3).startswith("PARTIAL")


def test_reference_floors_attached() -> None:
    # Every emitted layer block must carry the reference floors (spec §4d / §7).
    queries = _synthetic_queries(n_queries=10, n_docs=8, seed=5, signal=True)
    qrels = {
        qd.qid: {d: int(lab) for d, lab in zip(qd.doc_ids, qd.labels) if lab > 0}
        for qd in queries.values()
    }
    cv = cross_validate(queries, layer=7, n_folds=5, l2_grid=(1e-2, 1.0), inner_folds=3, epochs=40)
    blk = summarize_layer(cv, qrels)
    assert blk["floors"] == FLOORS
    assert set(FLOORS) == {"doc_id_random_ndcg10", "bm25_ndcg10", "latim_l7_ndcg10"}

    report = build_report({7: cv}, qrels, config={"n_folds": 5})
    assert report["floors"] == FLOORS
    assert report["scope_limit"]  # §6 scope limit present verbatim
    assert "7" in report["layers"] and report["layers"]["7"]["floors"] == FLOORS
    # No probe NDCG scalar without floors in the same block.
    assert "heldout_ndcg10_mean" in report["layers"]["7"]


def test_floor_constants_committed() -> None:
    assert DOC_ID_RANDOM_NDCG10 == 0.0704
    assert BM25_NDCG10 == 0.506
    assert LATIM_L7_NDCG10 == 0.0882
