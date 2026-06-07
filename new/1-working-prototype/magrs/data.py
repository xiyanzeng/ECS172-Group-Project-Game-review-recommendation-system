"""Data layer: load raw interactions/reviews and build base artifacts.

Lifted and modularized from ``final_project_ecs_172 (1).py``. Produces (and
later loads) everything the recommenders need *except* the SBERT game
embeddings and the trained projector, which live in :mod:`magrs.embeddings` and
:mod:`magrs.projector` respectively.

Base artifacts written by :func:`build_base`:
- ``users_items.csv``       user -> game interactions (playtime > 0)
- ``user_reviews.csv``      filtered user reviews
- ``game_reviews.csv``      per-game aggregated pos/neg review text
- ``game_ids.csv``          game_id, game_name, review_count (embedding order)
- ``mood_keywords.json``    seed mood vocabulary
- ``tfidf.pkl``             TF-IDF vectorizer + matrix over combined reviews
- ``baseline_data.pkl``     CF matrix, popularity, user history
"""

from __future__ import annotations

import ast
import gzip
import json
import pickle
from dataclasses import dataclass
from typing import Dict, List, Sequence, Set

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize
from tqdm import tqdm

from .config import MOOD_SEEDS, Paths

MIN_REVIEW_LENGTH = 20
MIN_REVIEWS_PER_GAME = 5
TFIDF_MAX_FEATURES = 8000


# ── Raw loaders ──────────────────────────────────────────────────────────────
def load_interactions(paths: Paths) -> pd.DataFrame:
    """Parse the user-items gzip into a (user, game, playtime) frame."""
    print("Loading user-item interactions...")
    records: List[Dict[str, object]] = []
    with gzip.open(paths.items_file, "rt", encoding="utf-8") as handle:
        for line in tqdm(handle):
            try:
                user = ast.literal_eval(line.strip())
                user_id = user["user_id"]
                for item in user.get("items", []):
                    records.append(
                        {
                            "user_id": user_id,
                            "game_id": str(item["item_id"]),
                            "game_name": item["item_name"],
                            "playtime_hours": item.get("playtime_forever", 0),
                        }
                    )
            except Exception:
                continue
    interactions = pd.DataFrame(records)
    interactions = interactions[interactions["playtime_hours"] > 0].copy()
    interactions.to_csv(paths.users_items_csv, index=False)
    print(
        f"Interactions={len(interactions):,}, "
        f"Users={interactions['user_id'].nunique():,}, "
        f"Games={interactions['game_id'].nunique():,}"
    )
    return interactions


def load_reviews(paths: Paths) -> pd.DataFrame:
    """Parse the user-reviews gzip into a (user, game, text, recommend) frame."""
    print("Loading user reviews...")
    records: List[Dict[str, object]] = []
    with gzip.open(paths.reviews_file, "rt", encoding="utf-8") as handle:
        for line in tqdm(handle):
            try:
                user = ast.literal_eval(line.strip())
                user_id = user["user_id"]
                for review in user.get("reviews", []):
                    records.append(
                        {
                            "user_id": user_id,
                            "game_id": str(review["item_id"]),
                            "review_text": review.get("review", ""),
                            "recommended": bool(review.get("recommend", False)),
                        }
                    )
            except Exception:
                continue
    reviews = pd.DataFrame(records)
    reviews = reviews[reviews["review_text"].str.len() > MIN_REVIEW_LENGTH].copy()
    reviews.to_csv(paths.user_reviews_csv, index=False)
    print(f"Reviews={len(reviews):,}")
    return reviews


def build_game_reviews(
    paths: Paths, interactions: pd.DataFrame, reviews: pd.DataFrame
) -> pd.DataFrame:
    """Aggregate per-game positive/negative review text and counts."""
    print("Aggregating game-level reviews...")
    pos_reviews = reviews[reviews["recommended"]]
    neg_reviews = reviews[~reviews["recommended"]]

    pos_agg = (
        pos_reviews.groupby("game_id")["review_text"]
        .apply(lambda x: " ".join(x.head(30)))
        .rename("pos_text")
    )
    neg_agg = (
        neg_reviews.groupby("game_id")["review_text"]
        .apply(lambda x: " ".join(x.head(20)))
        .rename("neg_text")
    )
    count_agg = reviews.groupby("game_id")["review_text"].count().rename("review_count")

    game_reviews = pd.concat([pos_agg, neg_agg, count_agg], axis=1).reset_index()
    game_reviews["pos_text"] = game_reviews["pos_text"].fillna("")
    game_reviews["neg_text"] = game_reviews["neg_text"].fillna("")
    game_reviews["combined_reviews"] = (
        game_reviews["pos_text"] + " " + game_reviews["neg_text"]
    ).str.strip()
    game_reviews = game_reviews[game_reviews["review_count"] >= MIN_REVIEWS_PER_GAME].copy()

    game_names = interactions[["game_id", "game_name"]].drop_duplicates("game_id")
    game_reviews = game_reviews.merge(game_names, on="game_id", how="left")
    game_reviews = game_reviews.dropna(subset=["combined_reviews"])
    game_reviews = game_reviews[game_reviews["combined_reviews"].str.len() > 0].copy()
    game_reviews["game_id"] = game_reviews["game_id"].astype(str)

    game_reviews.to_csv(paths.game_reviews_csv, index=False)
    game_reviews[["game_id", "game_name", "review_count"]].to_csv(
        paths.game_ids_csv, index=False
    )
    print(f"Games with enough reviews={len(game_reviews):,}")
    return game_reviews


def build_tfidf(paths: Paths, game_reviews: pd.DataFrame) -> None:
    """Fit a TF-IDF index over combined review text for the query baseline."""
    tfidf = TfidfVectorizer(max_features=TFIDF_MAX_FEATURES, stop_words="english")
    matrix = tfidf.fit_transform(game_reviews["combined_reviews"].tolist())
    with open(paths.tfidf_pkl, "wb") as handle:
        pickle.dump({"vectorizer": tfidf, "matrix": matrix}, handle)


def build_cf_data(
    paths: Paths, interactions: pd.DataFrame, game_ids: Sequence[str]
) -> Dict[str, object]:
    """Build the item-item CF matrix, popularity ranking, and user histories."""
    interactions = interactions[interactions["game_id"].isin(set(game_ids))].copy()
    all_users = interactions["user_id"].astype(str).unique().tolist()
    all_games = list(game_ids)
    user2idx = {u: i for i, u in enumerate(all_users)}
    game2idx = {g: i for i, g in enumerate(all_games)}
    idx2game = {i: g for g, i in game2idx.items()}

    rows = interactions["user_id"].astype(str).map(user2idx).values
    cols = interactions["game_id"].astype(str).map(game2idx).values
    vals = np.log1p(interactions["playtime_hours"].clip(lower=0).values) + 1.0
    mat = csr_matrix((vals, (rows, cols)), shape=(len(all_users), len(all_games)))
    # Normalize per game (column) so item-item cosine over user vectors is clean.
    mat_t_norm = normalize(mat.T, norm="l2").toarray()

    game_popularity = interactions["game_id"].value_counts().to_dict()
    popular_games = sorted(all_games, key=lambda g: -game_popularity.get(g, 0))
    user_history = (
        interactions.groupby("user_id")["game_id"]
        .apply(lambda x: set(map(str, x)))
        .to_dict()
    )

    cf_data = {
        "user2idx": user2idx,
        "game2idx": game2idx,
        "idx2game": idx2game,
        "popular_games": popular_games,
        "game_popularity": game_popularity,
        "user_history": user_history,
        "user_hist_size": {u: len(h) for u, h in user_history.items()},
        "mat_t_norm": mat_t_norm,
    }
    with open(paths.baseline_pkl, "wb") as handle:
        pickle.dump(cf_data, handle)
    return cf_data


def save_mood_keywords(paths: Paths) -> None:
    with open(paths.mood_keywords_json, "w", encoding="utf-8") as handle:
        json.dump(MOOD_SEEDS, handle, indent=2)


def build_base(paths: Paths) -> None:
    """Run the full base build (everything except SBERT embeddings/projector)."""
    paths.output_dir.mkdir(parents=True, exist_ok=True)
    if not paths.items_file.exists():
        raise FileNotFoundError(f"Missing input file: {paths.items_file}")
    if not paths.reviews_file.exists():
        raise FileNotFoundError(f"Missing input file: {paths.reviews_file}")

    interactions = load_interactions(paths)
    reviews = load_reviews(paths)
    game_reviews = build_game_reviews(paths, interactions, reviews)
    save_mood_keywords(paths)
    build_tfidf(paths, game_reviews)
    build_cf_data(paths, interactions, game_reviews["game_id"].tolist())
    print(f"Base build complete. Artifacts in {paths.output_dir}")


# ── Loaders for downstream modules ───────────────────────────────────────────
@dataclass
class BaseArtifacts:
    """In-memory bundle of base artifacts shared by recommend/evaluate."""

    cf: Dict[str, object]
    tfidf_vectorizer: object
    tfidf_matrix: object
    game_reviews: pd.DataFrame
    game_ids: List[str]
    gameid2name: Dict[str, str]
    tfidf_game2idx: Dict[str, int]

    @property
    def user_history(self) -> Dict[str, Set[str]]:
        return self.cf["user_history"]  # type: ignore[return-value]

    @property
    def user_hist_size(self) -> Dict[str, int]:
        return self.cf["user_hist_size"]  # type: ignore[return-value]

    @property
    def popular_games(self) -> List[str]:
        return self.cf["popular_games"]  # type: ignore[return-value]


def load_base(paths: Paths) -> BaseArtifacts:
    """Load base artifacts from disk into a :class:`BaseArtifacts` bundle."""
    with open(paths.baseline_pkl, "rb") as handle:
        cf = pickle.load(handle)
    with open(paths.tfidf_pkl, "rb") as handle:
        tfidf = pickle.load(handle)

    game_reviews = pd.read_csv(paths.game_reviews_csv).dropna(subset=["combined_reviews"])
    game_reviews["game_id"] = game_reviews["game_id"].astype(str)

    game_ids_df = pd.read_csv(paths.game_ids_csv)
    game_ids_df["game_id"] = game_ids_df["game_id"].astype(str)
    game_ids = game_ids_df["game_id"].tolist()
    gameid2name = dict(zip(game_ids_df["game_id"], game_ids_df["game_name"]))

    # TF-IDF rows are aligned to game_reviews order at fit time.
    tfidf_game_ids = game_reviews["game_id"].tolist()
    tfidf_game2idx = {g: i for i, g in enumerate(tfidf_game_ids)}

    return BaseArtifacts(
        cf=cf,
        tfidf_vectorizer=tfidf["vectorizer"],
        tfidf_matrix=tfidf["matrix"],
        game_reviews=game_reviews,
        game_ids=game_ids,
        gameid2name=gameid2name,
        tfidf_game2idx=tfidf_game2idx,
    )
