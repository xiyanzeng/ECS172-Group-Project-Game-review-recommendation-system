# Tag-Enhanced Hybrid Embeddings Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Blend SBERT-encoded Steam tags into each game's review embedding (0.7 review + 0.3 tag) and enrich the quality prior with Steam sentiment, improving HR@10, NDCG@10, and mood sensitivity without changing any downstream interfaces.

**Architecture:** A new Cell 1.5 loads `steam_games.json.gz` into two in-memory dicts (`game_tags_lookup`, `game_steam_sentiment`). Cell 3's embedding loop is extended to fuse a per-game mean-of-tag-embeddings (all unique tags pre-encoded in one SBERT batch) into the review vector before saving `game_embeddings.npy`. Cell 4 optionally blends the Steam sentiment float into the Bayesian recommend-rate prior. All other cells are unchanged — `game_embeddings.npy` stays 384d.

**Tech Stack:** Python 3, sentence-transformers (`all-MiniLM-L6-v2`), numpy, gzip/ast/json (stdlib). Runs on Google Colab GPU. Single file: `newmargs/untitled0.py`.

---

## File Map

| File | Change |
|---|---|
| `newmargs/untitled0.py:25-28` | Insert Cell 1.5 block after line 28 |
| `newmargs/untitled0.py:153-166` | Replace embedding loop body with fused version; add tag pre-embedding block before loop |
| `newmargs/untitled0.py:226-228` | Insert sentiment enrichment block between `game_sentiment` dict creation and `json.dump` |

No other files change.

---

## Task 1: Insert Cell 1.5 — Load Steam metadata

**Files:**
- Modify: `newmargs/untitled0.py:28` (insert after this line, before `# CELL 2`)

- [ ] **Step 1: Insert the new cell block**

In `newmargs/untitled0.py`, after line 28 (`subprocess.run([...])`), insert a blank line then the following block:

```python
# CELL 1.5: Load Steam game metadata (tags, genres, sentiment)
import gzip as _gzip, ast as _ast, json as _json

SENTIMENT_MAP = {
    'Overwhelmingly Positive': 0.95,
    'Very Positive':           0.85,
    'Positive':                0.75,
    'Mostly Positive':         0.65,
    'Mixed':                   0.50,
    'Mostly Negative':         0.35,
    'Negative':                0.20,
    'Very Negative':           0.10,
    'Overwhelmingly Negative': 0.05,
}

print('Loading Steam game metadata...')
game_tags_lookup = {}      # game_id -> list[str]  (tags + genres, deduplicated)
game_steam_sentiment = {}  # game_id -> float  (from SENTIMENT_MAP)

with _gzip.open(f'{DATA_DIR}/steam_games.json.gz', 'rt', encoding='utf-8') as _f:
    for _line in _f:
        try:
            _obj = _ast.literal_eval(_line.strip())
        except Exception:
            try:
                _obj = _json.loads(_line.strip())
            except Exception:
                continue
        _gid = str(_obj.get('id', ''))
        if not _gid:
            continue
        _tags   = _obj.get('tags',   []) or []
        _genres = _obj.get('genres', []) or []
        _merged = list(dict.fromkeys(_tags + _genres))  # deduplicate, preserve order
        if _merged:
            game_tags_lookup[_gid] = _merged
        _sent = _obj.get('sentiment', '')
        if _sent in SENTIMENT_MAP:
            game_steam_sentiment[_gid] = SENTIMENT_MAP[_sent]

print(f'Games with tags:      {len(game_tags_lookup)}')
print(f'Games with sentiment: {len(game_steam_sentiment)}')
assert len(game_tags_lookup)     > 20000, f'Expected >20k games with tags, got {len(game_tags_lookup)}'
assert len(game_steam_sentiment) > 10000, f'Expected >10k games with sentiment, got {len(game_steam_sentiment)}'
print('== Cell 1.5 Complete ==')
```

- [ ] **Step 2: Verify the block parses cleanly**

Run locally (not Colab) to check for syntax errors:

```bash
python3 -c "
import ast, pathlib
src = pathlib.Path('newmargs/untitled0.py').read_text()
ast.parse(src)
print('Syntax OK')
"
```

Expected output: `Syntax OK`

- [ ] **Step 3: Commit**

```bash
git add newmargs/untitled0.py
git commit -m "feat: add Cell 1.5 to load Steam tags and sentiment lookup"
```

---

## Task 2: Modify Cell 3 — Tag-enhanced embeddings

**Files:**
- Modify: `newmargs/untitled0.py:153-166` (the embedding loop, currently ends with `embeddings[i] = vec / norm if norm > 0 else vec`)

- [ ] **Step 1: Add tag pre-embedding block before the main loop**

In `newmargs/untitled0.py`, find the block starting at line 153:

```python
embeddings = np.zeros((len(game_reviews_df), dim), dtype=np.float32)
for i, gid in enumerate(game_reviews_df['game_id'].values):
```

Insert the following **immediately before** `embeddings = np.zeros(...)`:

```python
# Pre-embed all unique Steam tags in one batch (fast: ~339 tags)
print('Pre-embedding Steam tags...')
_all_tags = sorted({t for tags in game_tags_lookup.values() for t in tags})
_tag_raw = sbert.encode(_all_tags, batch_size=64, show_progress_bar=False, convert_to_numpy=True)
_tag_norms = np.linalg.norm(_tag_raw, axis=1, keepdims=True)
_tag_raw = _tag_raw / np.where(_tag_norms > 0, _tag_norms, 1)  # unit-normalize each tag vec
tag_text_to_emb = dict(zip(_all_tags, _tag_raw))
REVIEW_WEIGHT, TAG_WEIGHT = 0.7, 0.3
print(f'Embedded {len(_all_tags)} unique tags')
```

- [ ] **Step 2: Replace the loop body's final two lines**

The current loop ends with (lines 165-166):

```python
    norm = np.linalg.norm(vec)
    embeddings[i] = vec / norm if norm > 0 else vec   # unit-normalize once, here
```

Replace those two lines with:

```python
    # L2-normalize the review vector
    _rnorm = np.linalg.norm(vec)
    _review_unit = vec / _rnorm if _rnorm > 0 else vec

    # Fuse with tag embedding if this game has Steam tags
    _game_tags = game_tags_lookup.get(gid, [])
    _tag_vecs = [tag_text_to_emb[t] for t in _game_tags if t in tag_text_to_emb]
    if _tag_vecs:
        _tag_mean = np.mean(_tag_vecs, axis=0)   # already unit-normalized individually
        _fused = REVIEW_WEIGHT * _review_unit + TAG_WEIGHT * _tag_mean
    else:
        _fused = _review_unit

    _fnorm = np.linalg.norm(_fused)
    embeddings[i] = _fused / _fnorm if _fnorm > 0 else _fused
```

- [ ] **Step 3: Add inline verification after `np.save`**

After line 168 (`np.save(f'{OUTPUT_DIR}/game_embeddings.npy', embeddings)`), add:

```python
# Verify embeddings look correct
_norms = np.linalg.norm(embeddings, axis=1)
_nonzero = (embeddings.any(axis=1)).sum()
assert embeddings.shape[1] == 384, f'Expected 384d, got {embeddings.shape[1]}'
assert _nonzero > len(game_reviews_df) * 0.9, f'Too many zero embeddings: {_nonzero}/{len(game_reviews_df)}'
assert abs(_norms[_norms > 0].mean() - 1.0) < 0.01, 'Embeddings not unit-normalized'
_tagged = sum(1 for gid in game_reviews_df['game_id'] if gid in game_tags_lookup)
print(f'Games enriched with tags: {_tagged} / {len(game_reviews_df)} ({100*_tagged/len(game_reviews_df):.1f}%)')
print(f'Embedding shape: {embeddings.shape}  norms mean={_norms[_norms>0].mean():.4f}')
```

- [ ] **Step 4: Verify syntax**

```bash
python3 -c "
import ast, pathlib
src = pathlib.Path('newmargs/untitled0.py').read_text()
ast.parse(src)
print('Syntax OK')
"
```

Expected output: `Syntax OK`

- [ ] **Step 5: Commit**

```bash
git add newmargs/untitled0.py
git commit -m "feat: fuse Steam tag embeddings into game vectors (0.7 review + 0.3 tag)"
```

---

## Task 3: Modify Cell 4 — Enrich quality prior with Steam sentiment

**Files:**
- Modify: `newmargs/untitled0.py:226-228` (between `game_sentiment = {...}` dict creation and `json.dump`)

- [ ] **Step 1: Insert sentiment enrichment block**

Find this line (currently line 226):

```python
game_sentiment = {gid: float(shrunk.get(gid, GLOBAL)) for gid in valid_ids}
```

Insert the following **immediately after** that line, before `with open(f'{OUTPUT_DIR}/game_sentiment.json', 'w') as f:`:

```python
# Enrich quality prior with Steam sentiment (blended where available)
STEAM_SENT_WEIGHT = 0.3
_enriched = 0
for _gid in game_sentiment:
    _steam = game_steam_sentiment.get(_gid)
    if _steam is not None:
        game_sentiment[_gid] = (1 - STEAM_SENT_WEIGHT) * game_sentiment[_gid] + STEAM_SENT_WEIGHT * _steam
        _enriched += 1
print(f'Quality prior enriched for {_enriched} / {len(game_sentiment)} games with Steam sentiment')
```

- [ ] **Step 2: Add inline verification before the existing completion print**

Find the existing line 233:

```python
print('== Cell 4 Complete ==')
```

Insert this assert **immediately before** that line (do not add another completion print):

```python
assert min(vals) >= 0.0 and max(vals) <= 1.0, f'Quality prior out of [0,1]: {min(vals):.3f}-{max(vals):.3f}'
```

- [ ] **Step 3: Verify syntax**

```bash
python3 -c "
import ast, pathlib
src = pathlib.Path('newmargs/untitled0.py').read_text()
ast.parse(src)
print('Syntax OK')
"
```

Expected output: `Syntax OK`

- [ ] **Step 4: Commit**

```bash
git add newmargs/untitled0.py
git commit -m "feat: blend Steam sentiment into quality prior (STEAM_SENT_WEIGHT=0.3)"
```

---

## Task 4: End-to-end verification (Colab)

- [ ] **Step 1: Upload `steam_games.json.gz` to Google Drive**

In your Google Drive, place `steam_games.json.gz` alongside the other data files:

```
/content/drive/MyDrive/ECS172_Final/data/
    australian_users_items.json.gz   ← existing
    australian_user_reviews.json.gz  ← existing
    steam_games.json.gz              ← NEW — upload this
```

- [ ] **Step 2: Run Cells 0 → 1.5 and confirm output**

Expected output from Cell 1.5:
```
Loading Steam game metadata...
Games with tags:      ~31900
Games with sentiment: ~14000
== Cell 1.5 Complete ==
```
(Exact numbers will vary; both should be well above the assert thresholds.)

- [ ] **Step 3: Run Cell 2 (unchanged), then Cell 3 and confirm output**

Expected output additions from Cell 3:
```
Pre-embedding Steam tags...
Embedded 339 unique tags
...
Games enriched with tags: XXXX / YYYY (ZZ.Z%)
Embedding shape: (YYYY, 384)  norms mean=1.0000
```
The enrichment percentage should be ~80-85%. Shape must be `(N, 384)`.

- [ ] **Step 4: Run Cell 4 and confirm output**

Expected:
```
Quality prior enriched for XXXX / YYYY games with Steam sentiment
Quality prior for YYYY games | global rate 0.XXX
Range: 0.XXX - 0.XXX, Mean: 0.XXX
== Cell 4 Complete ==
```

- [ ] **Step 5: Run Cells 6 → 8 (unchanged) and record baseline metrics**

Write down the new HR@10 and NDCG@10 for all five methods. Compare to your previous run. MAGRS and AlphaRec should improve; Popularity and CF (which don't use embeddings) will stay flat.

- [ ] **Step 6: Run Cell 9 (mood sensitivity) and compare Jaccard distance**

The `avg_jaccard_dist` mean for MAGRS should increase relative to your baseline — mood queries now steer more distinctly because Horror/Funny/Story-Rich tags align with mood query text.

- [ ] **Step 7: Run Cells 10 and 11 (ablation + visualizations)**

These run unchanged. The ablation bars should shift relative to your previous run.

---

## Hyper-parameter tuning (optional, after baseline run)

If mood sensitivity improved but HR@10 didn't:
- Increase `REVIEW_WEIGHT` to `0.8`, decrease `TAG_WEIGHT` to `0.2` — tags may be dominating the signal for recommendation accuracy.

If HR@10 improved but mood sensitivity didn't change much:
- Decrease `REVIEW_WEIGHT` to `0.6`, increase `TAG_WEIGHT` to `0.4` — let tags contribute more to mood distinction.

If quality prior feels noisier after the change:
- Decrease `STEAM_SENT_WEIGHT` to `0.15` in Cell 4.

Both constants are defined at the top of their respective blocks and easy to find.
