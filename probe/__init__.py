"""Linear-probe diagnostic for frozen-Mamba relevance accessibility.

Implements ``docs/spec_lienar_probe_diagnostic.md`` (plan: ``docs/linear_probe_plan.md``):
a single boundary-crossing diagnostic that trains the *smallest possible* object — one
``Linear(d_model, 1)`` with the Mamba backbone fully frozen — to decide whether
query-document relevance is *linearly accessible* from the frozen post-norm document-span
pooled state (H3) or not (H1). It is NOT a reranker and NOT part of the training-free
contribution (spec §0).

Modules:
  * :mod:`probe.features` — representation extraction (§4a) + on-disk feature cache. The
    probe representation is ``layer.norm(hidden_states[ℓ])`` mean-pooled over the document
    span — the SAME post-norm state and ℓ-index convention as the LaTIM scorer, reusing
    :mod:`latim.capture` only (NOT ``latim_layer_scores``; the decomposition is irrelevant).
  * :mod:`probe.linear_probe` — the strictly-linear probe + pairwise-ranking training.
  * :mod:`probe.cv` — query-level cross-validation, nested-CV L2 selection, pair building.
"""

from probe.cv import (
    L2_GRID,
    CVResult,
    FoldResult,
    cross_validate,
    query_level_folds,
    query_level_folds_stratified,
    select_l2,
)
from probe.features import (
    EXTRACTION_LAYERS,
    ExtractionConfig,
    extract_pair_features,
    extract_query_features,
    load_query_features,
    save_query_features,
)
from probe.linear_probe import (
    BatchedLinearProbe,
    LinearProbe,
    PreparedTraining,
    QueryData,
    StandardScaler,
    TrainedProbe,
    build_pairs,
    fit_prepared,
    fit_prepared_grid,
    freeze_backbone,
    heldout_pairwise_loss,
    make_optimizer,
    prepare_training,
    train_probe,
)

__all__ = [
    "CVResult",
    "EXTRACTION_LAYERS",
    "ExtractionConfig",
    "FoldResult",
    "L2_GRID",
    "BatchedLinearProbe",
    "LinearProbe",
    "PreparedTraining",
    "QueryData",
    "StandardScaler",
    "TrainedProbe",
    "build_pairs",
    "cross_validate",
    "extract_pair_features",
    "extract_query_features",
    "fit_prepared",
    "fit_prepared_grid",
    "freeze_backbone",
    "heldout_pairwise_loss",
    "load_query_features",
    "make_optimizer",
    "prepare_training",
    "query_level_folds",
    "query_level_folds_stratified",
    "save_query_features",
    "select_l2",
    "train_probe",
]
