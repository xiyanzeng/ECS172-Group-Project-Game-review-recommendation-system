"""User baseline vectors e_u^(0) from positive review history."""

from __future__ import annotations

from typing import Dict, List, Optional, Set

import numpy as np
import pandas as pd

from .catalog import Catalog
from .config import MIN_POSITIVE_HISTORY, Paths


def load_positive_history(paths: Optional[Paths] = None) -> Dict[str, Set[str]]:
    """Map user_id -> set of game_ids they recommended (recommended == True)."""
    paths = paths or Paths.create()
    if not paths.user_reviews_csv.exists():
        raise FileNotFoundError(f"Missing {paths.user_reviews_csv}")

    reviews = pd.read_csv(paths.user_reviews_csv)
    reviews["user_id"] = reviews["user_id"].astype(str)
    reviews["game_id"] = reviews["game_id"].astype(str)
    pos = reviews[reviews["recommended"] == True]  # noqa: E712

    history: Dict[str, Set[str]] = {}
    for uid, group in pos.groupby("user_id"):
        history[str(uid)] = set(group["game_id"].tolist())
    return history


def build_user_vector(
    history: Set[str],
    catalog: Catalog,
) -> np.ndarray:
    """Average SBERT vectors of positively-reviewed games; L2-normalize -> e_u^(0)."""
    vecs = catalog.vectors_for(history)
    if vecs.shape[0] == 0:
        return np.zeros(catalog.dim, dtype=np.float32)
    mean = vecs.mean(axis=0)
    norm = np.linalg.norm(mean)
    if norm > 0:
        mean = mean / norm
    return mean.astype(np.float32)


def pick_demo_user(
    history_map: Dict[str, Set[str]],
    catalog: Catalog,
    min_games: int = MIN_POSITIVE_HISTORY,
) -> Optional[str]:
    """Pick a warm user with enough in-catalog positive reviews."""
    candidates: List[tuple[str, int]] = []
    for uid, games in history_map.items():
        in_catalog = sum(1 for g in games if g in catalog.gameid2row)
        if in_catalog >= min_games:
            candidates.append((uid, in_catalog))
    if not candidates:
        return None
    candidates.sort(key=lambda x: -x[1])
    return candidates[0][0]


def history_game_names(history: Set[str], catalog: Catalog, limit: int = 10) -> List[str]:
    """Return display names for games in history (in-catalog only)."""
    names = []
    for gid in history:
        if gid in catalog.gameid2name:
            names.append(catalog.gameid2name[gid])
        if len(names) >= limit:
            break
    return names
