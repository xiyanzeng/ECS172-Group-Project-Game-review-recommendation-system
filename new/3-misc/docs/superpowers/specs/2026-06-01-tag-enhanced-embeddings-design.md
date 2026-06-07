# Tag-Enhanced Hybrid Embeddings for MAGRS

**Date:** 2026-06-01  
**Codebase:** `newmargs/untitled0.py`  
**Goals:** Improve HR@10/NDCG@10 and mood sensitivity (Jaccard distance across moods)

---

## Problem

The current game embeddings are built exclusively from SBERT-encoded user review text. This has two weaknesses:

1. **Noisy mood signal** — reviews discuss mechanics, bugs, price, and company drama. The mood/genre signal is diluted.
2. **Cold-start gap** — games with few reviews produce poor embeddings, hurting AlphaRec and the mood component of MAGRS.

The newly added `steam_games.json.gz` (32,135 games, 85% ID overlap with interaction data) provides user-curated Steam tags (`Horror`, `Story Rich`, `Atmospheric`, `Funny`, `Co-op`, etc.) that are a direct, structured mood vocabulary. These tags are semantically close to SBERT-encoded mood query strings — e.g., embedding `"Horror"` lands near `"scary horror game with dark atmosphere"` — making them a natural enrichment signal in the same 384d space.

---

## Approach

Blend SBERT tag embeddings into each game's review embedding before saving `game_embeddings.npy`. The output remains 384d, so all downstream code (CF matrix, MAGRS reranker, evaluator, visualizations) is unchanged.

```
game_vec = L2_norm(0.7 * L2_norm(review_vec) + 0.3 * L2_norm(tag_vec))
```

For games with no Steam tags, `game_vec = L2_norm(review_vec)` (current behavior).

Also enrich the quality prior (Cell 4) by fusing the existing Bayesian recommend-rate with Steam's sentiment label where available.

---

## Changes

### New Cell 1.5 — Load Steam metadata

Insert immediately after Cell 1 (dependency install). Runs once and produces two dicts saved in memory for use by Cells 3 and 4:

**Inputs:** `steam_games.json.gz`

**Outputs (in-memory):**
- `game_tags_lookup: dict[str, list[str]]` — game_id → merged list of tags + genres
- `game_steam_sentiment: dict[str, float]` — game_id → numeric quality score

**Sentiment string → float mapping:**

| Steam label | Score |
|---|---|
| Overwhelmingly Positive | 0.95 |
| Very Positive | 0.85 |
| Positive | 0.75 |
| Mostly Positive | 0.65 |
| Mixed | 0.50 |
| Mostly Negative | 0.35 |
| Negative | 0.20 |
| Very Negative | 0.10 |
| Overwhelmingly Negative | 0.05 |
| "N user reviews" (any count string) | skip |

ID key: `str(obj["id"])` matches `game_id` strings used throughout the pipeline.

---

### Modified Cell 3 — Tag-enhanced embeddings

**After** computing `review_vec` for each game (the existing per-review mean-pooling block), add:

1. **Pre-embed all unique tags** — collect every tag that appears in `game_tags_lookup`, encode with SBERT in one batch (≈339 tags, fast). Cache as `tag_text_to_emb: dict[str, np.ndarray]`.

2. **Compute per-game tag vector** — for each game that has a `game_tags_lookup` entry:
   ```python
   tag_vecs = [tag_text_to_emb[t] for t in game_tags_lookup[gid] if t in tag_text_to_emb]
   tag_vec = np.mean(tag_vecs, axis=0) if tag_vecs else None
   ```

3. **Fuse** — replace the existing final embedding assignment:
   ```python
   # was: embeddings[i] = vec / norm
   if tag_vec is not None:
       r = review_vec / max(np.linalg.norm(review_vec), 1e-9)
       t = tag_vec   / max(np.linalg.norm(tag_vec),    1e-9)
       fused = 0.7 * r + 0.3 * t
   else:
       fused = review_vec
   norm = np.linalg.norm(fused)
   embeddings[i] = fused / norm if norm > 0 else fused
   ```

**Output:** `game_embeddings.npy` — shape unchanged `(N_games, 384)`. All downstream cells use this file without modification.

Mood profiles (bottom of Cell 3) are computed after embeddings are finalized, so they automatically benefit from the richer vectors.

---

### Modified Cell 4 — Enriched quality prior

After computing `shrunk` (Bayesian recommend-rate), fuse with Steam sentiment:

```python
STEAM_SENT_WEIGHT = 0.3
for gid in game_sentiment:
    steam_score = game_steam_sentiment.get(gid)
    if steam_score is not None:
        game_sentiment[gid] = (1 - STEAM_SENT_WEIGHT) * game_sentiment[gid] + STEAM_SENT_WEIGHT * steam_score
```

`game_sentiment.json` output is unchanged in format; values shift slightly for the ~85% of games with Steam sentiment data.

---

## What does NOT change

- Cell 0 (Drive mount), Cell 1 (pip install), Cell 2 (data loading/preprocessing)
- Cell 6 (CF matrix build, LOO split)
- Cell 7 (all recommendation functions — popularity, CF, TF-IDF, AlphaRec, MAGRS)
- Cell 8 (LOO evaluation)
- Cell 9 (mood sensitivity test)
- Cell 10 (ablation study)
- Cell 11 (visualizations)

No dimension change, no interface change, no retraining needed beyond re-running Cells 1.5, 3, and 4.

---

## Expected Impact

| Metric | Mechanism |
|---|---|
| HR@10 / NDCG@10 | Richer game embeddings → better AlphaRec KNN; better mood component in MAGRS reranker |
| Mood Jaccard distance | Tag vocabulary (`Horror`, `Funny`, `Story Rich`) aligns semantically with mood queries → more distinct recommendations per mood |
| Cold-start HR | Games with few reviews now get tag signal; was zero-signal for pure SBERT |
| Quality prior | Fused Bayesian rate + Steam sentiment → slightly better surface quality filtering |

---

## Hyper-parameters (tunable)

| Parameter | Default | Notes |
|---|---|---|
| Review weight | 0.7 | Reduce if tags are dominating |
| Tag weight | 0.3 | Increase for stronger mood signal |
| Steam sentiment weight | 0.3 | Increase if review quality prior is noisy |
