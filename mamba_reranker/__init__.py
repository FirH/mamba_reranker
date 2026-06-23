"""Training-free document reranking via Mamba selectivity matrices.

Extracts the input-dependent selectivity parameters (Δ_t, B_t, C_t) from a pretrained
Mamba model's ``x_proj`` projection *before* the selective scan runs, pools them over
document-span tokens, ranks candidates per matrix, and fuses the rankings with
Reciprocal Rank Fusion (Cormack et al. 2009).

References:
    Gu & Dao (2023), Mamba: Linear-Time Sequence Modeling with Selective State Spaces.
    Ali, Zimerman & Wolf (2024), The Hidden Attention of Mamba Models.
    Cormack, Clarke & Buettcher (2009), Reciprocal Rank Fusion.
"""

from mamba_reranker.ablation import AblationRunner
from mamba_reranker.cache import CacheRecord, build_query_cache, iter_cache, load_cache, save_cache
from mamba_reranker.evaluator import Evaluator
from mamba_reranker.extractor import (
    MambaProjectionExtractor,
    StopForwardException,
    pool_document_span,
    split_x_proj,
)
from mamba_reranker.pair_builder import Pair, PairBuilder
from mamba_reranker.rrf import ReciprocalRankFusion
from mamba_reranker.runner import ScoringRunner, hash_config
from mamba_reranker.scorer import CandidateScore, DocumentScorer, PerMatrixRanker

__all__ = [
    "AblationRunner",
    "CacheRecord",
    "CandidateScore",
    "DocumentScorer",
    "Evaluator",
    "MambaProjectionExtractor",
    "Pair",
    "PairBuilder",
    "PerMatrixRanker",
    "ReciprocalRankFusion",
    "ScoringRunner",
    "StopForwardException",
    "build_query_cache",
    "hash_config",
    "iter_cache",
    "load_cache",
    "pool_document_span",
    "save_cache",
    "split_x_proj",
]

__version__ = "0.1.0"
