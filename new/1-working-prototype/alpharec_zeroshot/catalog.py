"""Game catalog: SBERT embedding matrix + id/name lookups."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Set

import numpy as np
import pandas as pd

from .config import NEG_WEIGHT, POS_WEIGHT, Paths
from .sbert import encode_texts, get_sbert


@dataclass
class Catalog:
    """In-memory game catalog aligned to embedding rows."""

    embeddings: np.ndarray  # (n_games, dim), L2-normalized
    game_ids: List[str]
    gameid2row: Dict[str, int]
    gameid2name: Dict[str, str]
    row2gameid: Dict[int, str]

    @property
    def n_games(self) -> int:
        return len(self.game_ids)

    @property
    def dim(self) -> int:
        return int(self.embeddings.shape[1])

    def vectors_for(self, game_ids: Set[str]) -> np.ndarray:
        """Return embedding rows for the given game ids (skips unknown ids)."""
        rows = [self.gameid2row[g] for g in game_ids if g in self.gameid2row]
        if not rows:
            return np.zeros((0, self.dim), dtype=np.float32)
        return self.embeddings[rows]


def load_catalog(paths: Optional[Paths] = None) -> Catalog:
    """Load precomputed embeddings + game_ids.csv from outputs_local/."""
    paths = paths or Paths.create()
    if not paths.game_embeddings_npy.exists():
        raise FileNotFoundError(
            f"Missing {paths.game_embeddings_npy}. "
            "Run rebuild_catalog() or magrs embed first."
        )
    if not paths.game_ids_csv.exists():
        raise FileNotFoundError(f"Missing {paths.game_ids_csv}")

    embeddings = np.load(paths.game_embeddings_npy).astype(np.float32)
    game_ids_df = pd.read_csv(paths.game_ids_csv)
    game_ids_df["game_id"] = game_ids_df["game_id"].astype(str)
    game_ids = game_ids_df["game_id"].tolist()
    gameid2row = {gid: i for i, gid in enumerate(game_ids)}
    gameid2name = dict(zip(game_ids_df["game_id"], game_ids_df["game_name"]))

    if embeddings.shape[0] != len(game_ids):
        raise ValueError(
            f"Embedding rows ({embeddings.shape[0]}) != game_ids ({len(game_ids)})"
        )

    return Catalog(
        embeddings=embeddings,
        game_ids=game_ids,
        gameid2row=gameid2row,
        gameid2name=gameid2name,
        row2gameid={i: g for g, i in gameid2row.items()},
    )


def rebuild_catalog(paths: Optional[Paths] = None, model_name: str | None = None) -> Catalog:
    """Re-embed game_reviews.csv from scratch (<30s on ~1k games)."""
    from .config import SBERT_MODEL

    paths = paths or Paths.create()
    model_name = model_name or SBERT_MODEL

    if not paths.game_reviews_csv.exists():
        raise FileNotFoundError(
            f"Missing {paths.game_reviews_csv}. Run magrs build first."
        )

    game_reviews = pd.read_csv(paths.game_reviews_csv).dropna(subset=["combined_reviews"])
    game_reviews["game_id"] = game_reviews["game_id"].astype(str)
    game_reviews["pos_text"] = game_reviews["pos_text"].fillna("")
    game_reviews["neg_text"] = game_reviews["neg_text"].fillna("")
    print(f"Rebuilding catalog embeddings for {len(game_reviews)} games...")

    get_sbert(model_name)
    pos_embs = encode_texts(
        game_reviews["pos_text"].tolist(), model_name=model_name, show_progress=True
    )
    neg_embs = encode_texts(
        game_reviews["neg_text"].tolist(), model_name=model_name, show_progress=True
    )

    embeddings = np.zeros_like(pos_embs)
    for i, row in enumerate(game_reviews.itertuples()):
        has_neg = len(row.neg_text.strip()) > 10
        vec = POS_WEIGHT * pos_embs[i] - NEG_WEIGHT * neg_embs[i] if has_neg else pos_embs[i]
        norm = np.linalg.norm(vec)
        if norm > 0:
            vec = vec / norm
        embeddings[i] = vec

    embeddings = embeddings.astype(np.float32)
    paths.output_dir.mkdir(parents=True, exist_ok=True)
    np.save(paths.game_embeddings_npy, embeddings)
    game_reviews[["game_id", "game_name", "review_count"]].to_csv(
        paths.game_ids_csv, index=False
    )
    print(f"Saved {embeddings.shape} -> {paths.game_embeddings_npy}")
    return load_catalog(paths)
