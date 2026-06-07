"""Cached Sentence-BERT encoder (standalone, no magrs dependency)."""

from __future__ import annotations

from typing import Dict, List, Sequence, Union

import numpy as np

from .config import SBERT_MODEL

_MODEL_CACHE: Dict[str, object] = {}


def get_sbert(model_name: str = SBERT_MODEL):
    """Return a cached SentenceTransformer instance."""
    if model_name not in _MODEL_CACHE:
        from sentence_transformers import SentenceTransformer

        print(f"Loading Sentence-BERT ({model_name})...")
        _MODEL_CACHE[model_name] = SentenceTransformer(model_name)
    return _MODEL_CACHE[model_name]


def encode_texts(
    texts: Sequence[str],
    model_name: str = SBERT_MODEL,
    batch_size: int = 64,
    show_progress: bool = False,
) -> np.ndarray:
    """Encode strings to L2-normalized vectors, shape (n, dim)."""
    sbert = get_sbert(model_name)
    vecs = sbert.encode(
        list(texts),
        convert_to_numpy=True,
        batch_size=batch_size,
        show_progress_bar=show_progress,
    ).astype(np.float32)
    norms = np.linalg.norm(vecs, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return vecs / norms


def encode_text(text: str, model_name: str = SBERT_MODEL) -> np.ndarray:
    """Encode a single string to an L2-normalized vector."""
    return encode_texts([text], model_name=model_name)[0]
