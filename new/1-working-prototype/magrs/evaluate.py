"""Offline conversational evaluation with sliced metrics + alpha sweep.

Extends the original Cell 8 protocol with the offline intention simulator so we
can measure whether a *stated current mood* helps where collaborative filtering
is starved (cold-start, long-tail). For each eval user we hold out their last
game, simulate an intention sentence from it (no title -> no leakage), and score
every method.

Outputs:
- ``evaluation_results.csv``   aggregate + sliced metrics per method
- ``ablation_alpha.csv``       MAGRS P@10 / Cold / LT-hit across the alpha sweep
- ``eval_mood_sensitivity.csv``per-user Jaccard distance across moods (CF == 0)
- ``magrs_plots.png``          comparison + alpha curve + sensitivity histogram
"""

from __future__ import annotations

import math
import random
from typing import Dict, List, Optional, Set

import numpy as np
import pandas as pd
from tqdm import tqdm

from .config import MOOD_PHRASES, Paths
from .data import load_base
from .embeddings import encode_texts, load_embeddings, load_mood_profiles
from .intention import IntentionSimulator
from .projector import ProjectorBundle
from .recommend import Recommender

LONGTAIL_THRESHOLD = 50
COLD_THRESHOLD = 5
TOP_K = 10
ALPHA_DEFAULT = 0.4
ALPHA_SWEEP = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]


# ── metrics ──────────────────────────────────────────────────────────────────
def precision_at_k(ranked: List[str], relevant: Set[str], k: int) -> float:
    return sum(1 for x in ranked[:k] if x in relevant) / k


def recall_at_k(ranked: List[str], relevant: Set[str], k: int) -> float:
    if not relevant:
        return 0.0
    return sum(1 for x in ranked[:k] if x in relevant) / len(relevant)


def ndcg_at_k(ranked: List[str], relevant: Set[str], k: int) -> float:
    dcg = sum(1.0 / math.log2(i + 2) for i, x in enumerate(ranked[:k]) if x in relevant)
    idcg = sum(1.0 / math.log2(i + 2) for i in range(min(len(relevant), k)))
    return dcg / idcg if idcg > 0 else 0.0


def jaccard_distance(a: List[str], b: List[str]) -> float:
    sa, sb = set(a), set(b)
    union = sa | sb
    return 0.0 if not union else 1.0 - len(sa & sb) / len(union)


# ── evaluation harness ───────────────────────────────────────────────────────
class Evaluator:
    def __init__(self, paths: Paths, n_users: int = 1000, seed: int = 42):
        self.paths = paths
        self.n_users = n_users
        self.seed = seed

        self.base = load_base(paths)
        emb = load_embeddings(paths)
        self.embeddings = emb["embeddings"]
        self.gameid2row = emb["gameid2row"]
        self.mood_profiles = load_mood_profiles(paths)
        self.projector = ProjectorBundle.load(paths)
        self.rec = Recommender(
            self.base, self.embeddings, self.gameid2row, self.projector
        )

        # Intention simulator (reads salient keywords from aggregated reviews).
        gameid2text = dict(
            zip(self.base.game_reviews["game_id"], self.base.game_reviews["combined_reviews"])
        )
        self.simulator = IntentionSimulator(
            mood_profiles=self.mood_profiles,
            gameid2name=self.base.gameid2name,
            gameid2text=gameid2text,
        )

        self.user_hist_size = self.base.user_hist_size
        self.user_history = self.base.user_history
        self._prepare_eval_set()

    def _prepare_eval_set(self) -> None:
        """Determine held-out last game per user + long-tail game set."""
        interactions = pd.read_csv(self.paths.users_items_csv)
        interactions["game_id"] = interactions["game_id"].astype(str)

        counts = interactions["game_id"].value_counts()
        self.longtail_games: Set[str] = set(counts[counts < LONGTAIL_THRESHOLD].index)

        user_last: Dict[str, str] = {}
        for uid, grp in interactions.groupby("user_id"):
            games = grp["game_id"].tolist()
            if len(games) >= 2:
                user_last[str(uid)] = games[-1]
        self.user_last_game = user_last

        eval_users = [u for u in user_last if u in self.user_history]
        random.seed(self.seed)
        if len(eval_users) > self.n_users:
            eval_users = random.sample(eval_users, self.n_users)
        self.eval_users = eval_users

        # Precompute one intention sentence + embedding per eval user.
        texts = [self.simulator.simulate(user_last[u]) for u in eval_users]
        self.intention_text = dict(zip(eval_users, texts))
        z = encode_texts(texts)
        self.intention_vec = {u: z[i] for i, u in enumerate(eval_users)}

        print(
            f"Eval users: {len(eval_users)} | long-tail games "
            f"(<{LONGTAIL_THRESHOLD} players): {len(self.longtail_games)}"
        )

    # ── main sliced evaluation ───────────────────────────────────────────────
    def run(self, alpha: float = ALPHA_DEFAULT) -> pd.DataFrame:
        methods = ["popularity", "cf", "tfidf", "emb_knn", "linearmap", "magrs"]
        agg: Dict[str, Dict[str, list]] = {
            m: {
                "p10": [], "recall": [], "ndcg": [],
                "cold": [], "warm": [], "lt_hit": [], "lt_cov": [],
            }
            for m in methods
        }

        for uid in tqdm(self.eval_users, desc="evaluating"):
            gt = self.user_last_game[uid]
            relevant = {gt}
            history = set(self.user_history.get(uid, set())) - {gt}
            is_cold = self.user_hist_size.get(uid, 0) <= COLD_THRESHOLD
            is_longtail = gt in self.longtail_games
            query = self.intention_text[uid]
            z_int = self.intention_vec[uid]

            recs = {
                "popularity": self.rec.recommend_popularity(history, TOP_K),
                "cf": self.rec.recommend_cf(history, TOP_K),
                "tfidf": self.rec.recommend_tfidf(history, query, TOP_K),
                "emb_knn": self.rec.recommend_emb_knn(history, TOP_K),
                "linearmap": self.rec.recommend_linearmap(history, TOP_K),
                "magrs": self.rec.recommend_magrs(
                    history, query, TOP_K, alpha=alpha, z_intention=z_int
                ),
            }

            for m, ranked in recs.items():
                p = precision_at_k(ranked, relevant, TOP_K)
                agg[m]["p10"].append(p)
                agg[m]["recall"].append(recall_at_k(ranked, relevant, TOP_K))
                agg[m]["ndcg"].append(ndcg_at_k(ranked, relevant, TOP_K))
                agg[m]["lt_cov"].append(
                    sum(1 for g in ranked if g in self.longtail_games) / TOP_K
                )
                (agg[m]["cold"] if is_cold else agg[m]["warm"]).append(p)
                if is_longtail:
                    agg[m]["lt_hit"].append(p)

        names = {
            "popularity": "Popularity",
            "cf": "User-User CF",
            "tfidf": "TF-IDF (query)",
            "emb_knn": "EMB-KNN (frozen, ablation)",
            "linearmap": "LinearMap (history-only, ablation)",
            "magrs": "MAGRS (history+intention)",
        }
        rows = {}
        for m in methods:
            d = agg[m]
            rows[names[m]] = {
                "P@10": float(np.mean(d["p10"])),
                "Recall@10": float(np.mean(d["recall"])),
                "NDCG@10": float(np.mean(d["ndcg"])),
                "Cold P@10": float(np.mean(d["cold"])) if d["cold"] else 0.0,
                "Warm P@10": float(np.mean(d["warm"])) if d["warm"] else 0.0,
                "LT-Hit P@10": float(np.mean(d["lt_hit"])) if d["lt_hit"] else 0.0,
                "LT-Coverage": float(np.mean(d["lt_cov"])),
            }
        df = pd.DataFrame(rows).T
        df.to_csv(self.paths.eval_results_csv)
        return df

    # ── alpha sweep ──────────────────────────────────────────────────────────
    def alpha_sweep(self, alphas: Optional[List[float]] = None) -> pd.DataFrame:
        alphas = alphas or ALPHA_SWEEP
        rows = []
        for alpha in alphas:
            p10s, colds, lthits = [], [], []
            for uid in tqdm(self.eval_users, desc=f"alpha={alpha:.1f}", leave=False):
                gt = self.user_last_game[uid]
                history = set(self.user_history.get(uid, set())) - {gt}
                ranked = self.rec.recommend_magrs(
                    history, self.intention_text[uid], TOP_K,
                    alpha=alpha, z_intention=self.intention_vec[uid],
                )
                p = precision_at_k(ranked, {gt}, TOP_K)
                p10s.append(p)
                if self.user_hist_size.get(uid, 0) <= COLD_THRESHOLD:
                    colds.append(p)
                if gt in self.longtail_games:
                    lthits.append(p)
            rows.append(
                {
                    "alpha": alpha,
                    "P@10": float(np.mean(p10s)),
                    "Cold P@10": float(np.mean(colds)) if colds else 0.0,
                    "LT-Hit P@10": float(np.mean(lthits)) if lthits else 0.0,
                }
            )
        df = pd.DataFrame(rows)
        df.to_csv(self.paths.ablation_alpha_csv, index=False)
        return df

    # ── mood sensitivity (does the conversation steer recs?) ─────────────────
    def mood_sensitivity(self, n_sample: int = 100, alpha: float = ALPHA_DEFAULT) -> pd.DataFrame:
        moods = list(MOOD_PHRASES.keys())
        queries = [f"I want {MOOD_PHRASES[m]}" for m in moods]
        z_queries = encode_texts(queries)

        warm = [u for u in self.eval_users if self.user_hist_size.get(u, 0) > 10]
        random.seed(self.seed)
        sample = random.sample(warm, min(n_sample, len(warm)))

        rows = []
        for uid in tqdm(sample, desc="mood-sensitivity"):
            history = set(self.user_history.get(uid, set()))
            magrs_lists = [
                self.rec.recommend_magrs(history, queries[i], TOP_K, alpha=alpha,
                                         z_intention=z_queries[i])
                for i in range(len(moods))
            ]
            cf_list = self.rec.recommend_cf(history, TOP_K)  # mood-blind
            dists = [
                jaccard_distance(magrs_lists[i], magrs_lists[j])
                for i in range(len(moods))
                for j in range(i + 1, len(moods))
            ]
            cf_dists = [
                jaccard_distance(cf_list, cf_list)
                for _ in range(len(dists))
            ]
            rows.append(
                {
                    "uid": uid,
                    "magrs_jaccard": float(np.mean(dists)),
                    "cf_jaccard": float(np.mean(cf_dists)),
                }
            )
        df = pd.DataFrame(rows)
        df.to_csv(self.paths.sensitivity_csv, index=False)
        return df

    # ── plots ────────────────────────────────────────────────────────────────
    def plot(self, results: pd.DataFrame, alpha_df: pd.DataFrame, sens_df: pd.DataFrame) -> None:
        try:
            import matplotlib

            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
        except Exception as exc:  # pragma: no cover
            print(f"[plot] matplotlib unavailable: {exc}")
            return

        fig, axes = plt.subplots(1, 3, figsize=(20, 5))

        sub = results[["P@10", "Cold P@10", "LT-Hit P@10", "LT-Coverage"]]
        sub.plot(kind="bar", ax=axes[0], edgecolor="white")
        axes[0].set_title("Sliced metrics by method", fontweight="bold")
        axes[0].set_xticklabels(sub.index, rotation=25, ha="right", fontsize=8)
        axes[0].legend(fontsize=8)

        axes[1].plot(alpha_df["alpha"], alpha_df["P@10"], "-o", label="P@10")
        axes[1].plot(alpha_df["alpha"], alpha_df["Cold P@10"], "-s", label="Cold P@10")
        axes[1].plot(alpha_df["alpha"], alpha_df["LT-Hit P@10"], "-^", label="LT-Hit P@10")
        axes[1].set_title("Alpha sweep (history <-> intention)", fontweight="bold")
        axes[1].set_xlabel("alpha (intention weight)")
        axes[1].legend(fontsize=8)

        axes[2].hist(sens_df["magrs_jaccard"], bins=20, color="#2ecc71",
                     edgecolor="white", alpha=0.85)
        axes[2].axvline(sens_df["magrs_jaccard"].mean(), color="#e74c3c",
                        linestyle="--", linewidth=2,
                        label=f"MAGRS mean={sens_df['magrs_jaccard'].mean():.3f}")
        axes[2].axvline(0.0, color="gray", linestyle=":", label="CF = 0 (mood-blind)")
        axes[2].set_title("Mood sensitivity (Jaccard distance)", fontweight="bold")
        axes[2].set_xlabel("avg Jaccard distance across moods")
        axes[2].legend(fontsize=8)

        plt.tight_layout()
        plt.savefig(self.paths.plots_png, dpi=150, bbox_inches="tight")
        print(f"Saved plots: {self.paths.plots_png}")


def run_full_evaluation(paths: Paths, n_users: int = 1000) -> Dict[str, pd.DataFrame]:
    ev = Evaluator(paths, n_users=n_users)
    results = ev.run()
    print("\n=== Sliced evaluation ===")
    print(results.round(4).to_string())

    alpha_df = ev.alpha_sweep()
    print("\n=== Alpha sweep ===")
    print(alpha_df.round(4).to_string(index=False))

    sens_df = ev.mood_sensitivity()
    print("\n=== Mood sensitivity ===")
    print(
        f"MAGRS avg Jaccard distance = {sens_df['magrs_jaccard'].mean():.4f}  "
        f"(CF = {sens_df['cf_jaccard'].mean():.4f}, mood-blind)"
    )

    ev.plot(results, alpha_df, sens_df)
    return {"results": results, "alpha": alpha_df, "sensitivity": sens_df}
