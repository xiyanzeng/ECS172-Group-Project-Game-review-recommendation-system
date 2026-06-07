#!/usr/bin/env python3
"""
Local MAGRS pipeline (no Colab dependencies).

Usage:
  python3 "final_project_ecs_172 (1).py" build
  python3 "final_project_ecs_172 (1).py" demo --mood "relaxing cozy game"
"""

from __future__ import annotations

import argparse
import ast
import gzip
import json
import pickle
import random
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import normalize
from tqdm import tqdm
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer


MOOD_SEEDS = {
    "relaxing": ["relaxing", "chill", "calm", "peaceful", "casual", "easy"],
    "competitive": ["competitive", "intense", "challenging", "hard", "pvp", "ranked"],
    "scary": ["scary", "horror", "creepy", "dark", "fear", "tense"],
    "creative": ["creative", "building", "sandbox", "craft", "design", "explore"],
    "social": ["multiplayer", "friends", "coop", "team", "online", "community"],
    "funny": ["funny", "humor", "laugh", "silly", "fun", "lighthearted"],
    "story": ["story", "narrative", "plot", "character", "emotional", "lore"],
    "action": ["action", "fast", "combat", "shooting", "fighting", "adrenaline"],
    "nostalgic": ["retro", "classic", "pixel", "oldschool", "nostalgic", "vintage"],
    "immersive": ["immersive", "atmospheric", "realistic", "detailed", "beautiful", "deep"],
}


def simple_tokenize(text: str) -> List[str]:
    text = text.lower()
    text = re.sub(r"[^a-z0-9\s\-']", " ", text)
    return [tok for tok in text.split() if len(tok) > 1]


def mood_cosine_similarity(keys: Sequence[str], vec_a: Dict[str, float], vec_b: Dict[str, float]) -> float:
    a = [vec_a.get(k, 0.0) for k in keys]
    b = [vec_b.get(k, 0.0) for k in keys]
    dot = sum(x * y for x, y in zip(a, b))
    norm_a = sum(x * x for x in a) ** 0.5
    norm_b = sum(y * y for y in b) ** 0.5
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return float(dot / (norm_a * norm_b))


@dataclass
class Paths:
    data_dir: Path
    output_dir: Path
    items_file: Path
    reviews_file: Path


class MAGRSLocal:
    def __init__(self, paths: Paths, min_review_length: int = 20, min_reviews_per_game: int = 5):
        self.paths = paths
        self.min_review_length = min_review_length
        self.min_reviews_per_game = min_reviews_per_game
        self.analyzer = SentimentIntensityAnalyzer()
        self.mood_keywords: Dict[str, List[str]] = {k: list(v) for k, v in MOOD_SEEDS.items()}

    def validate_inputs(self) -> None:
        if not self.paths.items_file.exists():
            raise FileNotFoundError(f"Missing input file: {self.paths.items_file}")
        if not self.paths.reviews_file.exists():
            raise FileNotFoundError(f"Missing input file: {self.paths.reviews_file}")
        self.paths.output_dir.mkdir(parents=True, exist_ok=True)

    def load_interactions(self) -> pd.DataFrame:
        print("Loading user-item interactions...")
        records: List[Dict[str, object]] = []
        with gzip.open(self.paths.items_file, "rt", encoding="utf-8") as handle:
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
        interactions.to_csv(self.paths.output_dir / "users_items.csv", index=False)
        print(
            f"Interactions={len(interactions):,}, "
            f"Users={interactions['user_id'].nunique():,}, "
            f"Games={interactions['game_id'].nunique():,}"
        )
        return interactions

    def load_reviews(self) -> pd.DataFrame:
        print("Loading user reviews...")
        records: List[Dict[str, object]] = []
        with gzip.open(self.paths.reviews_file, "rt", encoding="utf-8") as handle:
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
        reviews = reviews[reviews["review_text"].str.len() > self.min_review_length].copy()
        reviews.to_csv(self.paths.output_dir / "user_reviews.csv", index=False)
        print(f"Reviews={len(reviews):,}")
        return reviews

    def build_game_reviews(self, interactions: pd.DataFrame, reviews: pd.DataFrame) -> pd.DataFrame:
        print("Aggregating game-level reviews...")
        pos_reviews = reviews[reviews["recommended"]]
        neg_reviews = reviews[~reviews["recommended"]]

        pos_agg = pos_reviews.groupby("game_id")["review_text"].apply(lambda x: " ".join(x.head(30))).rename("pos_text")
        neg_agg = neg_reviews.groupby("game_id")["review_text"].apply(lambda x: " ".join(x.head(20))).rename("neg_text")
        count_agg = reviews.groupby("game_id")["review_text"].count().rename("review_count")

        game_reviews = pd.concat([pos_agg, neg_agg, count_agg], axis=1).reset_index()
        game_reviews["pos_text"] = game_reviews["pos_text"].fillna("")
        game_reviews["neg_text"] = game_reviews["neg_text"].fillna("")
        game_reviews["combined_reviews"] = (game_reviews["pos_text"] + " " + game_reviews["neg_text"]).str.strip()
        game_reviews = game_reviews[game_reviews["review_count"] >= self.min_reviews_per_game].copy()

        game_names = interactions[["game_id", "game_name"]].drop_duplicates("game_id")
        game_reviews = game_reviews.merge(game_names, on="game_id", how="left")
        game_reviews = game_reviews.dropna(subset=["combined_reviews"])
        game_reviews = game_reviews[game_reviews["combined_reviews"].str.len() > 0].copy()
        game_reviews["game_id"] = game_reviews["game_id"].astype(str)

        game_reviews.to_csv(self.paths.output_dir / "game_reviews.csv", index=False)
        game_reviews[["game_id", "game_name", "review_count"]].to_csv(self.paths.output_dir / "game_ids.csv", index=False)
        print(f"Games with enough reviews={len(game_reviews):,}")
        return game_reviews

    def maybe_expand_keywords_with_w2v(self, game_reviews: pd.DataFrame) -> None:
        try:
            from gensim.models import Word2Vec  # type: ignore
        except Exception:
            print("`gensim` not installed -> using seed mood keywords only.")
            return

        sentences = [simple_tokenize(txt) for txt in tqdm(game_reviews["combined_reviews"], desc="Tokenizing")]
        print("Training Word2Vec for mood expansion...")
        w2v = Word2Vec(sentences, vector_size=150, window=8, min_count=2, workers=4, epochs=10, sg=1)
        w2v.save(str(self.paths.output_dir / "w2v_game_reviews.model"))

        expanded: Dict[str, List[str]] = {}
        for mood, seeds in MOOD_SEEDS.items():
            keywords = set(seeds)
            for seed in seeds:
                if seed in w2v.wv:
                    for word, score in w2v.wv.most_similar(seed, topn=30):
                        if score > 0.5:
                            keywords.add(word)
            expanded[mood] = sorted(keywords)
        self.mood_keywords = expanded
        print("Mood keywords expanded with Word2Vec.")

    def save_mood_keywords(self) -> None:
        with open(self.paths.output_dir / "mood_keywords.json", "w", encoding="utf-8") as handle:
            json.dump(self.mood_keywords, handle, indent=2)

    def build_game_mood_profiles(self, game_reviews: pd.DataFrame) -> Dict[str, Dict[str, float]]:
        def game_profile(text: str) -> Dict[str, float]:
            chunks = [c.strip() for c in text.replace("!", ".").replace("?", ".").split(".")]
            sentences = [c for c in chunks if len(c) > 3]
            scores = {m: 0.0 for m in self.mood_keywords}
            counts = {m: 0 for m in self.mood_keywords}
            for sent in sentences:
                sent_lower = sent.lower()
                sent_score = self.analyzer.polarity_scores(sent_lower)["compound"]
                for mood, words in self.mood_keywords.items():
                    if any(w in sent_lower for w in words):
                        scores[mood] += sent_score
                        counts[mood] += 1
            for mood in scores:
                if counts[mood] == 0:
                    scores[mood] = 0.5
                else:
                    avg = scores[mood] / counts[mood]
                    scores[mood] = (avg + 1.0) / 2.0
            return scores

        profiles: Dict[str, Dict[str, float]] = {}
        for _, row in tqdm(game_reviews.iterrows(), total=len(game_reviews), desc="Mood profiles"):
            profiles[row["game_id"]] = game_profile(row["combined_reviews"])
        with open(self.paths.output_dir / "game_mood_profiles.json", "w", encoding="utf-8") as handle:
            json.dump(profiles, handle)
        return profiles

    def build_retrieval_index(self, game_reviews: pd.DataFrame) -> Dict[str, object]:
        tfidf = TfidfVectorizer(max_features=8000, stop_words="english")
        tfidf_matrix = tfidf.fit_transform(game_reviews["combined_reviews"].tolist())
        with open(self.paths.output_dir / "tfidf.pkl", "wb") as handle:
            pickle.dump({"vectorizer": tfidf, "matrix": tfidf_matrix}, handle)
        return {"vectorizer": tfidf, "matrix": tfidf_matrix}

    def build_cf_data(self, interactions: pd.DataFrame, game_ids: Sequence[str]) -> Dict[str, object]:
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
        mat_t_norm = normalize(mat.T, norm="l2").toarray()
        game_popularity = interactions["game_id"].value_counts().to_dict()
        popular_games = sorted(all_games, key=lambda g: -game_popularity.get(g, 0))
        user_history = interactions.groupby("user_id")["game_id"].apply(lambda x: set(map(str, x))).to_dict()

        cf_data = {
            "user2idx": user2idx,
            "game2idx": game2idx,
            "idx2game": idx2game,
            "popular_games": popular_games,
            "user_history": user_history,
            "user_hist_size": {u: len(h) for u, h in user_history.items()},
            "mat_t_norm": mat_t_norm,
        }
        with open(self.paths.output_dir / "baseline_data.pkl", "wb") as handle:
            pickle.dump(cf_data, handle)
        return cf_data

    def build(self) -> None:
        self.validate_inputs()
        interactions = self.load_interactions()
        reviews = self.load_reviews()
        game_reviews = self.build_game_reviews(interactions, reviews)
        self.maybe_expand_keywords_with_w2v(game_reviews)
        self.save_mood_keywords()
        self.build_game_mood_profiles(game_reviews)
        self.build_retrieval_index(game_reviews)
        self.build_cf_data(interactions, game_reviews["game_id"].tolist())
        print(f"Build complete. Artifacts written to {self.paths.output_dir}")

    def demo(self, mood_query: str, topk: int, user_id: Optional[str] = None) -> None:
        with open(self.paths.output_dir / "baseline_data.pkl", "rb") as handle:
            cf_data = pickle.load(handle)
        with open(self.paths.output_dir / "tfidf.pkl", "rb") as handle:
            tfidf_data = pickle.load(handle)
        with open(self.paths.output_dir / "mood_keywords.json", "r", encoding="utf-8") as handle:
            self.mood_keywords = json.load(handle)
        with open(self.paths.output_dir / "game_mood_profiles.json", "r", encoding="utf-8") as handle:
            game_mood_profiles = json.load(handle)
        game_ids_df = pd.read_csv(self.paths.output_dir / "game_ids.csv")
        game_ids_df["game_id"] = game_ids_df["game_id"].astype(str)
        gameid2name = dict(zip(game_ids_df["game_id"], game_ids_df["game_name"]))
        tfidf_game_ids = game_ids_df["game_id"].tolist()
        tfidf_game2idx = {gid: i for i, gid in enumerate(tfidf_game_ids)}

        def query_mood_vector(query: str) -> Optional[Dict[str, float]]:
            q = query.lower()
            sentiment = self.analyzer.polarity_scores(q)["compound"]
            scores = {m: 0.0 for m in self.mood_keywords}
            found = False
            for mood, words in self.mood_keywords.items():
                if any(w in q for w in words):
                    scores[mood] += (sentiment + 1.0) / 2.0
                    found = True
            if not found:
                return None
            total = sum(scores.values())
            if total > 0:
                scores = {k: v / total for k, v in scores.items()}
            return scores

        def recommend_cf(uid: str, k: int) -> List[str]:
            already = cf_data["user_history"].get(uid, set())
            game2idx = cf_data["game2idx"]
            idx2game = cf_data["idx2game"]
            hist_idx = [game2idx[g] for g in already if g in game2idx]
            if not hist_idx:
                return [g for g in cf_data["popular_games"] if g not in already][:k]
            scores = np.asarray(cf_data["mat_t_norm"][hist_idx].dot(cf_data["mat_t_norm"].T).sum(axis=0)).flatten()
            for i in hist_idx:
                scores[i] = -1
            top_idx = np.argsort(scores)[::-1][:k]
            return [idx2game[i] for i in top_idx]

        users = list(cf_data["user_history"].keys())
        if not users:
            raise RuntimeError("No users found in baseline data. Run build first.")
        if user_id and user_id in cf_data["user_history"]:
            uid = user_id
        else:
            warm_users = [u for u in users if cf_data["user_hist_size"].get(u, 0) > 10]
            uid = warm_users[0] if warm_users else random.choice(users)

        query_vec = tfidf_data["vectorizer"].transform([mood_query])
        query_mood = query_mood_vector(mood_query)
        candidates = recommend_cf(uid, topk * 4)
        scored: List[Dict[str, object]] = []
        for rank, gid in enumerate(candidates):
            if gid not in tfidf_game2idx:
                continue
            tfidf_score = float(cosine_similarity(query_vec, tfidf_data["matrix"][tfidf_game2idx[gid]])[0][0])
            cf_score = 1.0 - rank / max(1, len(candidates))
            mood_score = 0.0
            if query_mood is not None and gid in game_mood_profiles:
                mood_score = mood_cosine_similarity(list(self.mood_keywords.keys()), query_mood, game_mood_profiles[gid])
            final_score = 0.3 * cf_score + 0.3 * tfidf_score + 0.4 * mood_score
            scored.append(
                {
                    "game_id": gid,
                    "game_name": gameid2name.get(gid, gid),
                    "score": final_score,
                    "cf_score": cf_score,
                    "semantic_score": tfidf_score,
                    "mood_score": mood_score,
                }
            )

        scored.sort(key=lambda x: float(x["score"]), reverse=True)
        print(f"\nDemo user: {uid}")
        print(f"Mood query: {mood_query}")
        print(f"Top-{topk} recommendations:")
        for row in scored[:topk]:
            print(
                f"  - {row['game_name']:<40} "
                f"score={row['score']:.4f} "
                f"(cf={row['cf_score']:.3f}, semantic={row['semantic_score']:.3f}, mood={row['mood_score']:.3f})"
            )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Local MAGRS (Mood-Aware Game Recommendation System).")
    parser.add_argument("command", choices=["build", "demo"], help="`build` creates artifacts; `demo` prints recommendations.")
    parser.add_argument("--data-dir", default=".", help="Directory containing the input .json.gz files.")
    parser.add_argument("--output-dir", default="outputs_local", help="Directory where artifacts are written.")
    parser.add_argument("--items-file", default="australian_users_items.json.gz", help="User-items gzip file name.")
    parser.add_argument("--reviews-file", default="australian_user_reviews.json.gz", help="User-reviews gzip file name.")
    parser.add_argument("--mood", default="relaxing cozy game", help="Mood query for demo command.")
    parser.add_argument("--topk", type=int, default=10, help="Top-k recommendations.")
    parser.add_argument("--user-id", default=None, help="Optional user id for demo command.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    paths = Paths(
        data_dir=Path(args.data_dir).resolve(),
        output_dir=Path(args.output_dir).resolve(),
        items_file=(Path(args.data_dir) / args.items_file).resolve(),
        reviews_file=(Path(args.data_dir) / args.reviews_file).resolve(),
    )
    app = MAGRSLocal(paths=paths)
    if args.command == "build":
        app.build()
    else:
        app.demo(mood_query=args.mood, topk=args.topk, user_id=args.user_id)


if __name__ == "__main__":
    main()