"""Local SBERT game embeddings + zero-shot mood profiles.

Ports Colab Cell 3 to run locally. For each game we encode its positive and
negative review text with ``all-MiniLM-L6-v2`` and combine them
(``0.7 * pos - 0.3 * neg``) into a single L2-normalized 384-d vector. We also
derive a zero-shot mood profile by comparing each game vector to natural-language
mood descriptions.

Outputs:
- ``game_embeddings.npy``      (n_games, 384) float32, row-aligned to game_ids.csv
- ``game_ids.csv``             rewritten in embedding order (game_id, name, count)
- ``game_mood_profiles.json``  per-game {mood: score in [0, 1]}
"""

from __future__ import annotations

import json
from typing import Dict, Optional

import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity

from .config import MOOD_DESCRIPTIONS, SBERT_MODEL, Paths

POS_WEIGHT = 0.7
NEG_WEIGHT = 0.3
_MODEL_CACHE: Dict[str, object] = {}


def get_sbert(model_name: str = SBERT_MODEL):
    """Return a cached SentenceTransformer (load is the expensive part)."""
    if model_name not in _MODEL_CACHE:
        from sentence_transformers import SentenceTransformer  # local import: heavy

        print(f"Loading Sentence-BERT ({model_name})...")
        _MODEL_CACHE[model_name] = SentenceTransformer(model_name)
    return _MODEL_CACHE[model_name]


def build_embeddings(paths: Paths, model_name: str = SBERT_MODEL) -> np.ndarray:
    """Embed every game and persist embeddings + mood profiles to disk."""
    game_reviews = pd.read_csv(paths.game_reviews_csv).dropna(subset=["combined_reviews"])
    game_reviews["game_id"] = game_reviews["game_id"].astype(str)
    game_reviews["pos_text"] = game_reviews["pos_text"].fillna("")
    game_reviews["neg_text"] = game_reviews["neg_text"].fillna("")
    print(f"Games to embed: {len(game_reviews)}")

    sbert = get_sbert(model_name)

    mood_names = list(MOOD_DESCRIPTIONS.keys())
    mood_desc_embs = sbert.encode(
        list(MOOD_DESCRIPTIONS.values()), convert_to_numpy=True, show_progress_bar=False
    )

    print("Embedding positive reviews...")
    pos_embs = sbert.encode(
        game_reviews["pos_text"].tolist(),
        batch_size=64,
        show_progress_bar=True,
        convert_to_numpy=True,
    )
    print("Embedding negative reviews...")
    neg_embs = sbert.encode(
        game_reviews["neg_text"].tolist(),
        batch_size=64,
        show_progress_bar=True,
        convert_to_numpy=True,
    )

    print("Combining embeddings + building mood profiles...")
    embeddings = np.zeros_like(pos_embs)
    game_mood_profiles: Dict[str, Dict[str, float]] = {}
    for i, row in enumerate(game_reviews.itertuples()):
        has_neg = len(row.neg_text.strip()) > 10
        vec = POS_WEIGHT * pos_embs[i] - NEG_WEIGHT * neg_embs[i] if has_neg else pos_embs[i]
        norm = np.linalg.norm(vec)
        if norm > 0:
            vec = vec / norm
        embeddings[i] = vec

        sims = cosine_similarity([vec], mood_desc_embs)[0]
        game_mood_profiles[row.game_id] = {
            mood: float((sim + 1) / 2) for mood, sim in zip(mood_names, sims)
        }

    embeddings = embeddings.astype(np.float32)
    np.save(paths.game_embeddings_npy, embeddings)
    # Rewrite game_ids.csv in the exact embedding row order to guarantee alignment.
    game_reviews[["game_id", "game_name", "review_count"]].to_csv(
        paths.game_ids_csv, index=False
    )
    with open(paths.game_mood_profiles_json, "w", encoding="utf-8") as handle:
        json.dump(game_mood_profiles, handle)

    print(f"Embedding shape: {embeddings.shape}")
    print(f"Mood profiles built: {len(game_mood_profiles)}")
    return embeddings


def load_embeddings(paths: Paths) -> Dict[str, object]:
    """Load embeddings + the id<->row mapping used by recommenders."""
    embeddings = np.load(paths.game_embeddings_npy)
    game_ids_df = pd.read_csv(paths.game_ids_csv)
    game_ids_df["game_id"] = game_ids_df["game_id"].astype(str)
    gameid2row = {gid: i for i, gid in enumerate(game_ids_df["game_id"].tolist())}
    return {
        "embeddings": embeddings,
        "gameid2row": gameid2row,
        "row2gameid": {i: g for g, i in gameid2row.items()},
    }


def load_mood_profiles(paths: Paths) -> Dict[str, Dict[str, float]]:
    with open(paths.game_mood_profiles_json, "r", encoding="utf-8") as handle:
        return json.load(handle)


def encode_texts(texts, model_name: str = SBERT_MODEL) -> np.ndarray:
    """Encode a list of strings to L2-normalized 384-d vectors (n, 384)."""
    sbert = get_sbert(model_name)
    vecs = sbert.encode(
        list(texts), convert_to_numpy=True, batch_size=64, show_progress_bar=False
    ).astype(np.float32)
    norms = np.linalg.norm(vecs, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return vecs / norms


def encode_text(text: str, model_name: str = SBERT_MODEL) -> np.ndarray:
    """Encode a single string to an L2-normalized 384-d vector."""
    return encode_texts([text], model_name=model_name)[0]
