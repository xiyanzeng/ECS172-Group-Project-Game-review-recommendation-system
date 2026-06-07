# ECS172 Group Project — Game Review Recommendation System

**MAGRS** (Mood-Aware Game Recommendation System): a conversational recommender that blends a user's play history with a natural-language *intention* (e.g. "something cozy and slow") using AlphaRec-style language-to-behavior projection.

---

## Repository layout

```
new/
  1-working-prototype/     # active, modular pipeline (run everything from here)
    magrs/                 # core package: data, embeddings, projector, recommend, eval
    alpharec_zeroshot/     # zero-shot EMB-KNN demo (no training)
    cli.py                 # build | embed | train | eval | chat
    requirements.txt
    magrs_colab_gpu.ipynb  # self-contained Colab GPU runner
    data/                  # raw .json.gz inputs (gitignored; see data/README.md)
    outputs_local/         # generated artifacts (gitignored)
  2-outdated/              # superseded monolithic Colab exports and early scripts
  3-misc/                  # AI-generated design docs and implementation plans
    docs/superpowers/
```

---

## Quick start

```bash
cd new/1-working-prototype
pip install -r requirements.txt

python3 cli.py build      # preprocess raw data → base artifacts
python3 cli.py embed      # SBERT game embeddings + mood profiles
python3 cli.py train      # train linear projector W (InfoNCE)
python3 cli.py eval       # sliced conversational evaluation + plots
python3 cli.py chat --intention "something cozy and slow" --topk 10
```

**AlphaRec zero-shot** (no projector training):

```bash
cd new/1-working-prototype
python -m alpharec_zeroshot --mood "fast-paced action to blow off steam" --sweep
```

**Google Colab GPU:** open `new/1-working-prototype/magrs_colab_gpu.ipynb`, mount Drive, point `DATA_DIR` at your gzip files.

---

## Architecture report

### Abstract

We build a mood-aware game recommender over ~1,000 Steam titles and sparse user–item interactions. Game semantics come from aggregated review text encoded with Sentence-BERT (`all-MiniLM-L6-v2`, 384-d). A lightweight linear projector maps language space into a behavior space trained with InfoNCE on co-play signals. At inference, a user's history vector and a live intention sentence are alpha-blended before cosine retrieval. Offline evaluation holds out each user's last game, simulates an intention from that game (without title leakage), and reports sliced metrics on cold-start and long-tail subsets.

### 1. Data layer

| Source | Role |
|--------|------|
| `australian_users_items.json.gz` | User playtime / ownership → sparse CF matrix |
| `australian_user_reviews.json.gz` | Per-user recommendations + review text |

**`build`** parses gzip JSON into tabular artifacts: user histories, popularity ranking, per-game aggregated positive/negative review corpora, and a TF-IDF index. A VADER sentiment pass seeds mood-keyword statistics. Outputs land in `outputs_local/` (`baseline_data.pkl`, `tfidf.pkl`, CSVs).

### 2. Semantic embedding layer

**`embed`** encodes each game's review text:

\[
\mathbf{z}_i = \mathrm{normalize}\big(0.7\,\mathbf{e}_i^{+} - 0.3\,\mathbf{e}_i^{-}\big)
\]

where \(\mathbf{e}_i^{\pm}\) are SBERT encodings of positive/negative review aggregates.

**Zero-shot mood profiles:** each game vector is compared (cosine) to ten natural-language mood descriptions (relaxing, competitive, scary, …) → `game_mood_profiles.json`.

### 3. Behavior projector (AlphaRec linear map)

**`train`** fits a single weight matrix \(W \in \mathbb{R}^{128 \times 384}\) with InfoNCE:

\[
\mathcal{L} = -\log \frac{\exp(\cos(\mathbf{e}_u, \mathbf{e}_{i^+})/\tau)}{\exp(\cos(\mathbf{e}_u, \mathbf{e}_{i^+})/\tau) + \sum_{j \in \mathcal{N}} \exp(\cos(\mathbf{e}_u, \mathbf{e}_j)/\tau)}
\]

User representations use leave-one-out means over co-played games. Linearity of \(W\) allows blending history and intention *before* projection — the key AlphaRec homomorphism property exploited at inference.

### 4. Recommendation methods

| Method | Mechanism |
|--------|-----------|
| `popularity` | Non-personalized popularity baseline |
| `cf` | User–user collaborative filtering on normalized CF matrix |
| `tfidf` | Lexical query-to-review retrieval |
| `emb_knn` | Frozen SBERT mean-history + cosine (internal ablation) |
| `linearmap` | Projected history only (internal ablation) |
| **`magrs`** | \(\tilde{\mathbf{z}} = (1-\alpha)\,\mathbf{z}_{\mathrm{hist}} + \alpha\,\mathbf{z}_{\mathrm{intention}}\), then cosine over projected catalog |

**Intention pipeline:** user text (or offline simulator) → SBERT → alpha-blend with history → retrieve top-\(K\).

### 5. Evaluation protocol

**`eval`** for each user: hold out last game as ground truth; simulate intention from held-out game's mood profile + salient review tokens (title tokens stripped → no leakage). Metrics: P@10, R@10, HR@10, NDCG@10 overall and sliced by cold-start (\(\leq 5\) interactions) and long-tail (game popularity \(\leq 50\)). Alpha sweep \([0, 1]\) and per-user mood-sensitivity (Jaccard distance across mood perturbations).

### 6. Zero-shot path (AlphaRec EMB-KNN)

`alpharec_zeroshot/` implements Path B: no PyTorch training. User profile = mean of positive-review game vectors; blend with mood sentence; cosine top-\(K\). Suited for sparse catalogs where parametric CF overfits.

### 7. Superseded work

`new/2-outdated/` retains monolithic Colab exports (`final_project_ecs_172 *.py`, `untitled0.py`) including experimental tag-enhanced embedding fusion (0.7 review + 0.3 Steam tag SBERT) and Steam-sentiment quality priors — superseded by the modular `magrs/` package but kept for reference.

`new/3-misc/docs/superpowers/` holds AI-assisted design specs and implementation plans for those tag enhancements.

---

## Audit summary (since last commit)

| Category | Contents | Status |
|----------|----------|--------|
| **Working prototype** | `magrs/`, `cli.py`, `alpharec_zeroshot/`, Colab notebook, `requirements.txt` | Modular, runnable from `new/1-working-prototype/` |
| **Outdated** | Monolithic local script + two Colab exports | Archived under `new/2-outdated/` |
| **Misc** | Superpowers design/plan markdown, local `outputs_local/` artifacts | Docs in `new/3-misc/`; artifacts gitignored |
