"""AlphaRec-style intention blend + cosine EMB-KNN retrieval."""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Set

import numpy as np

from .catalog import Catalog
from .sbert import encode_text


@dataclass
class Recommendation:
    game_id: str
    game_name: str
    score: float


def blend(
    e_history: np.ndarray,
    e_intention: np.ndarray,
    alpha: float,
) -> np.ndarray:
    """Intention-aware fusion: e_tilde = (1 - alpha) * e_u^(0) + alpha * e_intention."""
    fused = (1.0 - alpha) * e_history + alpha * e_intention
    norm = np.linalg.norm(fused)
    if norm > 0:
        fused = fused / norm
    return fused.astype(np.float32)


def embed_intention(text: str) -> np.ndarray:
    """Encode mood / intention text with SBERT."""
    return encode_text(text)


def build_query_vector(
    e_history: np.ndarray,
    intention_text: str,
    alpha: float,
    e_intention: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Full pipeline: embed intention (if needed) + alpha blend."""
    z_int = e_intention if e_intention is not None else embed_intention(intention_text)
    if alpha >= 1.0 - 1e-9:
        return z_int
    if alpha <= 1e-9:
        hist = e_history.copy()
        norm = np.linalg.norm(hist)
        return (hist / norm if norm > 0 else hist).astype(np.float32)
    return blend(e_history, z_int, alpha)


def recommend(
    query_vec: np.ndarray,
    catalog: Catalog,
    k: int = 5,
    exclude: Optional[Set[str]] = None,
) -> List[Recommendation]:
    """Cosine similarity vs catalog; return top-k (excluding owned/history games)."""
    exclude = exclude or set()
    scores = catalog.embeddings @ query_vec.astype(np.float32)
    order = np.argsort(-scores)
    results: List[Recommendation] = []
    for idx in order:
        gid = catalog.row2gameid[int(idx)]
        if gid in exclude:
            continue
        results.append(
            Recommendation(
                game_id=gid,
                game_name=catalog.gameid2name.get(gid, gid),
                score=float(scores[idx]),
            )
        )
        if len(results) >= k:
            break
    return results


def recommend_from_mood(
    catalog: Catalog,
    intention_text: str,
    e_history: Optional[np.ndarray] = None,
    alpha: float = 0.4,
    k: int = 5,
    exclude: Optional[Set[str]] = None,
) -> List[Recommendation]:
    """Convenience: history optional (cold = zero vector + alpha=1)."""
    dim = catalog.dim
    hist = e_history if e_history is not None else np.zeros(dim, dtype=np.float32)
    if alpha >= 1.0 - 1e-9:
        query = embed_intention(intention_text)
    elif np.linalg.norm(hist) < 1e-9:
        query = embed_intention(intention_text)
    else:
        query = build_query_vector(hist, intention_text, alpha)
    return recommend(query, catalog, k=k, exclude=exclude)
