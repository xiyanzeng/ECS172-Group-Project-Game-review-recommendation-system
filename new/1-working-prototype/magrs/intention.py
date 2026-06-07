"""Conversation -> intention text -> embedding -> alpha-blend with history.

This module is the pluggable seam for the conversational front-end. In live
use, an LLM (or the user directly) produces an *intention sentence* describing
the current mood ("I want something cozy and slow"). For reproducible offline
evaluation we provide a deterministic simulator that turns a held-out game into
a plausible mood sentence — without ever revealing the game's title (no leakage).

Public API:
- ``IntentionSimulator.simulate(game_id)`` -> intention text
- ``embed_intention(text)``                -> L2-normalized SBERT vector
- ``blend(z_history, z_intention, alpha)`` -> fused user vector
"""

from __future__ import annotations

import os
import re
from collections import Counter
from typing import Dict, List, Optional

import numpy as np

from .config import MOOD_PHRASES, SBERT_MODEL
from .embeddings import encode_text

# Minimal stopword set for pulling salient, non-title content words from reviews.
_STOPWORDS = {
    "the", "and", "a", "to", "of", "is", "it", "in", "this", "that", "for",
    "you", "with", "but", "on", "are", "was", "have", "not", "be", "as", "so",
    "if", "or", "an", "my", "me", "at", "all", "just", "your", "they", "can",
    "out", "get", "really", "very", "more", "one", "like", "good", "great",
    "game", "games", "play", "playing", "played", "player", "players", "fun",
    "time", "best", "love", "would", "much", "well", "lot", "even", "still",
    "make", "made", "back", "way", "people", "thing", "things", "buy", "money",
    "hours", "hour", "review", "recommend", "recommended", "steam",
}


def _title_tokens(name: str) -> set:
    return {t for t in re.split(r"[^a-z0-9]+", (name or "").lower()) if t}


def blend(z_history: np.ndarray, z_intention: np.ndarray, alpha: float) -> np.ndarray:
    """Intention-aware fusion (AlphaRec Sec 5.3): (1-a)*hist + a*intention."""
    return (1.0 - alpha) * z_history + alpha * z_intention


def embed_intention(text: str, model_name: str = SBERT_MODEL) -> np.ndarray:
    """Encode an intention sentence to a normalized SBERT vector."""
    return encode_text(text, model_name=model_name)


class IntentionSimulator:
    """Turns a target game into a mood sentence (offline stand-in for the user)."""

    def __init__(
        self,
        mood_profiles: Dict[str, Dict[str, float]],
        gameid2name: Optional[Dict[str, str]] = None,
        gameid2text: Optional[Dict[str, str]] = None,
        use_keywords: bool = True,
        backend: str = "template",
    ):
        self.mood_profiles = mood_profiles
        self.gameid2name = gameid2name or {}
        self.gameid2text = gameid2text or {}
        self.use_keywords = use_keywords
        self.backend = backend

    # ── Mood + keyword extraction ────────────────────────────────────────────
    def top_moods(self, game_id: str, k: int = 2) -> List[str]:
        profile = self.mood_profiles.get(game_id)
        if not profile:
            return []
        return [m for m, _ in sorted(profile.items(), key=lambda x: -x[1])[:k]]

    def _salient_keywords(self, game_id: str, k: int = 2) -> List[str]:
        text = self.gameid2text.get(game_id, "")
        if not text:
            return []
        banned = _STOPWORDS | _title_tokens(self.gameid2name.get(game_id, ""))
        tokens = [
            t
            for t in re.split(r"[^a-z]+", text.lower())
            if len(t) > 3 and t not in banned
        ]
        if not tokens:
            return []
        return [w for w, _ in Counter(tokens).most_common(k)]

    # ── Intention generation ─────────────────────────────────────────────────
    def simulate(self, game_id: str) -> str:
        """Produce an intention sentence for the held-out target game."""
        if self.backend == "llm":
            text = self._simulate_llm(game_id)
            if text:
                return text
        return self._simulate_template(game_id)

    def _simulate_template(self, game_id: str) -> str:
        moods = self.top_moods(game_id, k=2)
        phrases = [MOOD_PHRASES.get(m, m) for m in moods]
        if not phrases:
            base = "I'm in the mood for a fun game to play"
        elif len(phrases) == 1:
            base = f"I want {phrases[0]}"
        else:
            base = f"I want {phrases[0]}, and also {phrases[1]}"
        if self.use_keywords:
            kws = self._salient_keywords(game_id, k=2)
            if kws:
                base += f" — something with {' and '.join(kws)}"
        return base

    def _simulate_llm(self, game_id: str) -> Optional[str]:
        """Optional OpenAI backend. Returns None if unavailable (offline-safe)."""
        api_key = os.environ.get("OPENAI_API_KEY")
        if not api_key:
            return None
        try:
            from openai import OpenAI  # type: ignore

            client = OpenAI(api_key=api_key)
            moods = self.top_moods(game_id, k=3)
            prompt = (
                "Write one short first-person sentence describing what kind of game "
                "I feel like playing right now. Do NOT name any specific game. "
                f"The vibe should be: {', '.join(moods) or 'fun'}."
            )
            resp = client.chat.completions.create(
                model=os.environ.get("MAGRS_LLM_MODEL", "gpt-4o-mini"),
                messages=[{"role": "user", "content": prompt}],
                temperature=0.7,
                max_tokens=40,
            )
            return resp.choices[0].message.content.strip()
        except Exception as exc:  # pragma: no cover - network/credential dependent
            print(f"[intention] LLM backend failed, falling back to template: {exc}")
            return None
