"""MAGRS: Conversational, mood-aware game recommendation system.

A modular package that upgrades the original MAGRS pipeline into a
conversational, current-mood-aware recommender. A user (or an offline LLM
simulator) describes what they feel like playing; that intention is embedded
and blended with their play history using AlphaRec-style intention-aware fusion
over a trained linear projector.

Modules
-------
- config:      shared paths + constants (mood descriptions/seeds, defaults).
- data:        load interactions/reviews, build CF matrix, popularity, history.
- embeddings:  local SBERT MiniLM game embeddings + zero-shot mood profiles.
- projector:   trainable linear map W (InfoNCE) turning language space into
               behavior space.
- intention:   conversation -> intention text -> embedding -> alpha-blend.
- recommend:   popularity, user-user CF, tfidf, emb_knn, linearmap, magrs.
- evaluate:    sliced metrics + offline intention simulator + alpha sweep.
"""

__all__ = [
    "config",
    "data",
    "embeddings",
    "projector",
    "intention",
    "recommend",
    "evaluate",
]
