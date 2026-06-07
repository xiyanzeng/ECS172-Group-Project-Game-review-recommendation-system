# AlphaRec Zero-Shot Demo (Path B)

Standalone demonstration of the **EMB-KNN zero-shot baseline** from [AlphaRec](https://github.com/LehengTHU/AlphaRec) (ICLR 2025). No PyTorch training, no graph convolution — only SBERT embeddings and cosine retrieval with optional intention blending.

## Why this folder exists

With a catalog of ~1,000 games, training an MLP or GCN on a sparse interaction matrix risks severe overfitting. Path B avoids that:

- **Immunity to sparsity** — recommendations come from semantic content, not dense collaborative signals.
- **Instant "training"** — the model is a `(n_games, 384)` matrix; building it takes seconds.
- **Presentation-ready** — you can state that you validated AlphaRec's language-space homomorphism hypothesis without fitting parametric weights on tiny data.

## Folder layout

```
alpharec_zeroshot/
  __main__.py                # python -m alpharec_zeroshot
  demo.py                    # CLI demo: warm + cold + optional alpha sweep
  config.py                  # paths, SBERT model, defaults, example moods
  sbert.py                   # cached SentenceTransformer + L2-normalized encode
  catalog.py                 # load / rebuild game embedding matrix
  profiles.py                # positive review history → e_u^(0)
  recommend.py               # alpha blend + cosine top-K
  README.md
```

This package does **not** import `magrs/`. It reads prebuilt artifacts from `outputs_local/` in the working-prototype directory.

## Prerequisites

From `new/1-working-prototype/`:

```bash
pip install -r requirements.txt
```

Ensure these exist (from `python3 cli.py build` and `python3 cli.py embed`):

- `outputs_local/game_embeddings.npy`
- `outputs_local/game_ids.csv`
- `outputs_local/user_reviews.csv`

## Quick start

Run from **`new/1-working-prototype/`** so imports resolve correctly:

```bash
# Full demo: warm user + cold start + default mood
python -m alpharec_zeroshot

# Custom mood
python -m alpharec_zeroshot --mood "something relaxing and cozy to unwind with"

# Cold start only (no user history)
python -m alpharec_zeroshot --cold-only --mood "fast-paced action with combat"

# Alpha sweep plot -> outputs_local/alpharec_alpha_sweep.png
python -m alpharec_zeroshot --sweep

# Specific user
python -m alpharec_zeroshot --user-id 76561197970982479 --alpha 0.5 --topk 10
```

## Pipeline (math)

| Symbol | Meaning |
|--------|---------|
| `e_i` | SBERT vector for game *i* (catalog row) |
| `e_u^(0)` | Mean of vectors for games user reviewed positively, L2-normalized |
| `e_intention` | SBERT embed of mood text |
| `e_tilde` | `(1 - α) e_u^(0) + α e_intention` |
| Retrieval | `argmax_k cos(e_tilde, e_i)` over catalog |

- **Warm start**: `α ∈ (0, 1)`, history from `user_reviews.csv` where `recommended == True`.
- **Cold start**: `α = 1` or `--cold-only` → pure mood match.

## Presentation talking points

1. **Constraint**: ~1k games → we skipped parametric CF training to avoid overfitting.
2. **Method**: AlphaRec EMB-KNN zero-shot baseline — language homomorphism without learned projector.
3. **Warm vs cold**: Same pipeline; warm users get `e_u^(0)` from positive reviews, cold users rely only on real-time mood.
4. **Alpha sweep**: `python -m alpharec_zeroshot --sweep` shows how top-1 shifts from history (`α→0`) to intention (`α→1`).

## Optional: rebuild embeddings

```bash
python -m alpharec_zeroshot --rebuild
```

Or in Python:

```python
from alpharec_zeroshot.catalog import rebuild_catalog
from alpharec_zeroshot.config import Paths

catalog = rebuild_catalog(Paths.create())
```

## Reference

Sheng et al., *Language Representations Can be What Recommenders Need*, ICLR 2025.  
Code: https://github.com/LehengTHU/AlphaRec
