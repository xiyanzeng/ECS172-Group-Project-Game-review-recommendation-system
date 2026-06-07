"""Recommenders: popularity, user-user CF, tfidf, emb_knn, linearmap, magrs.

All methods share one signature style: they take an explicit ``history`` set of
game ids (so evaluation can hold out a target game without mutating global
state) and return a ranked list of game ids with history removed.

Method roles
------------
- ``popularity``  : non-personalized baseline.
- ``cf``          : user-user / item-item collaborative filtering (strong on popular items).
- ``tfidf``       : lexical query-to-review retrieval baseline.
- ``emb_knn``     : FROZEN SBERT mean (the original mislabeled "AlphaRec"); internal ablation.
- ``linearmap``   : trained projector, history only; internal ablation.
- ``magrs``       : trained projector + intention blend (the conversational system).
"""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Set

import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

from .data import BaseArtifacts
from .intention import blend, embed_intention
from .projector import ProjectorBundle


class Recommender:
    def __init__(
        self,
        base: BaseArtifacts,
        embeddings: np.ndarray,
        gameid2row: Dict[str, int],
        projector: Optional[ProjectorBundle] = None,
    ):
        self.base = base
        self.cf = base.cf
        self.embeddings = embeddings
        self.gameid2row = gameid2row
        self.row2gameid = {i: g for g, i in gameid2row.items()}
        self.projector = projector

        self.game2idx: Dict[str, int] = self.cf["game2idx"]  # type: ignore[assignment]
        self.idx2game: Dict[int, str] = self.cf["idx2game"]  # type: ignore[assignment]
        self.mat_t_norm: np.ndarray = self.cf["mat_t_norm"]  # type: ignore[assignment]
        self.popular_games: List[str] = self.cf["popular_games"]  # type: ignore[assignment]

        # Behavior-space game matrix (projected) — precomputed once.
        self.E: Optional[np.ndarray] = (
            projector.project(embeddings) if projector is not None else None
        )

    # ── helpers ──────────────────────────────────────────────────────────────
    def _popularity_fallback(self, history: Set[str], k: int) -> List[str]:
        return [g for g in self.popular_games if g not in history][:k]

    def _rank_from_scores(
        self, scores: np.ndarray, row2id, history: Set[str], k: int
    ) -> List[str]:
        order = np.argsort(scores)[::-1]
        out: List[str] = []
        for i in order:
            gid = row2id[int(i)]
            if gid in history:
                continue
            out.append(gid)
            if len(out) >= k:
                break
        return out

    # ── baselines ─────────────────────────────────────────────────────────────
    def recommend_popularity(self, history: Set[str], k: int = 10) -> List[str]:
        return self._popularity_fallback(history, k)

    def recommend_cf(self, history: Set[str], k: int = 10) -> List[str]:
        hist_idx = [self.game2idx[g] for g in history if g in self.game2idx]
        if not hist_idx:
            return self._popularity_fallback(history, k)
        scores = np.asarray(
            self.mat_t_norm[hist_idx].dot(self.mat_t_norm.T).sum(axis=0)
        ).flatten()
        for i in hist_idx:
            scores[i] = -np.inf
        top_idx = np.argsort(scores)[::-1][:k]
        return [self.idx2game[int(i)] for i in top_idx]

    def recommend_tfidf(self, history: Set[str], query: str, k: int = 10) -> List[str]:
        query_vec = self.base.tfidf_vectorizer.transform([query])
        scores = cosine_similarity(query_vec, self.base.tfidf_matrix)[0]
        g2i = self.base.tfidf_game2idx
        for g in history:
            if g in g2i:
                scores[g2i[g]] = -np.inf
        order = np.argsort(scores)[::-1][:k]
        tfidf_ids = list(g2i.keys())
        return [tfidf_ids[int(i)] for i in order]

    # ── embedding methods ───────────────────────────────────────────────────
    def _history_rows(self, history: Set[str]) -> List[int]:
        return [self.gameid2row[g] for g in history if g in self.gameid2row]

    def recommend_emb_knn(self, history: Set[str], k: int = 10) -> List[str]:
        """FROZEN SBERT mean cosine (original 'AlphaRec'); internal ablation."""
        rows = self._history_rows(history)
        if not rows:
            return self._popularity_fallback(history, k)
        user_vec = self.embeddings[rows].mean(axis=0)
        scores = cosine_similarity([user_vec], self.embeddings)[0]
        return self._rank_from_scores(scores, self.row2gameid, history, k)

    def recommend_linearmap(self, history: Set[str], k: int = 10) -> List[str]:
        """Trained projector, history only (no intention); internal ablation."""
        if self.projector is None or self.E is None:
            raise RuntimeError("Projector required for linearmap. Train it first.")
        rows = self._history_rows(history)
        if not rows:
            return self._popularity_fallback(history, k)
        z_hist = self.embeddings[rows].mean(axis=0)
        e_u = self.projector.project(z_hist)
        scores = self.E @ e_u
        return self._rank_from_scores(scores, self.row2gameid, history, k)

    def recommend_magrs(
        self,
        history: Set[str],
        intention_text: str,
        k: int = 10,
        alpha: float = 0.4,
        z_intention: Optional[np.ndarray] = None,
    ) -> List[str]:
        """Trained projector + intention blend — the conversational system.

        ``z_intention`` may be passed precomputed to avoid re-encoding the same
        sentence repeatedly (e.g. across an alpha sweep).
        """
        if self.projector is None or self.E is None:
            raise RuntimeError("Projector required for magrs. Train it first.")
        if z_intention is None:
            z_intention = embed_intention(intention_text)

        rows = self._history_rows(history)
        if not rows:
            # Cold start with no usable history -> pure intention steering.
            z_tilde = z_intention
        else:
            z_hist = self.embeddings[rows].mean(axis=0)
            z_tilde = blend(z_hist, z_intention, alpha)

        e_u = self.projector.project(z_tilde)
        scores = self.E @ e_u
        return self._rank_from_scores(scores, self.row2gameid, history, k)
