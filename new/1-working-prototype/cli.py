#!/usr/bin/env python3
"""MAGRS command-line entrypoint.

Subcommands
-----------
- ``build``  preprocess raw data -> CF matrix, popularity, TF-IDF, histories.
- ``embed``  build local SBERT game embeddings + zero-shot mood profiles.
- ``train``  train the linear projector W (InfoNCE) and save projector.pt.
- ``eval``   run the sliced conversational evaluation + alpha sweep + plots.
- ``chat``   offline demo: print mood-aware recs for a typed intention sentence.

Typical first run:
    python3 cli.py build         # (skip if outputs_local already populated)
    python3 cli.py embed
    python3 cli.py train
    python3 cli.py eval
    python3 cli.py chat --intention "something cozy and slow" --user-id <uid>
"""

from __future__ import annotations

import argparse
import random

from magrs.config import Paths
from magrs.data import build_base, load_base
from magrs.embeddings import (
    build_embeddings,
    load_embeddings,
    load_mood_profiles,
)
from magrs.evaluate import run_full_evaluation
from magrs.intention import embed_intention
from magrs.projector import ProjectorBundle, TrainConfig, train_projector
from magrs.recommend import Recommender


def _paths(args) -> Paths:
    return Paths.create(
        data_dir=args.data_dir,
        output_dir=args.output_dir,
        items_file=args.items_file,
        reviews_file=args.reviews_file,
    )


def cmd_build(args) -> None:
    build_base(_paths(args))


def cmd_embed(args) -> None:
    build_embeddings(_paths(args))


def cmd_train(args) -> None:
    paths = _paths(args)
    base = load_base(paths)
    emb = load_embeddings(paths)
    cfg = TrainConfig(
        out_dim=args.out_dim,
        tau=args.tau,
        epochs=args.epochs,
        batch_size=args.batch_size,
        n_neg=args.n_neg,
        lr=args.lr,
    )
    bundle = train_projector(
        emb["embeddings"], emb["gameid2row"], base.user_history, cfg=cfg
    )
    bundle.save(paths)
    print(f"Saved projector -> {paths.projector_pt}")


def cmd_eval(args) -> None:
    run_full_evaluation(_paths(args), n_users=args.n_users)


def cmd_chat(args) -> None:
    paths = _paths(args)
    base = load_base(paths)
    emb = load_embeddings(paths)
    mood_profiles = load_mood_profiles(paths)
    projector = ProjectorBundle.load(paths)
    rec = Recommender(base, emb["embeddings"], emb["gameid2row"], projector)

    # Pick a user: requested, else a warm user, else cold start (empty history).
    users = list(base.user_history.keys())
    uid = args.user_id
    if uid not in base.user_history:
        warm = [u for u in users if base.user_hist_size.get(u, 0) > 10]
        random.seed(0)
        uid = warm[0] if warm else (random.choice(users) if users else None)
    history = set(base.user_history.get(uid, set())) if uid else set()

    z_int = embed_intention(args.intention)
    recs = rec.recommend_magrs(history, args.intention, k=args.topk,
                               alpha=args.alpha, z_intention=z_int)

    print(f"\nUser: {uid}  (history size = {len(history)})")
    print(f"Intention: \"{args.intention}\"  (alpha={args.alpha})")
    print(f"\nTop-{args.topk} mood-aware recommendations:")
    for i, gid in enumerate(recs, 1):
        name = base.gameid2name.get(gid, gid)
        profile = mood_profiles.get(gid, {})
        top_mood = max(profile, key=profile.get) if profile else "?"
        print(f"  {i:2d}. {name:<45} (mood: {top_mood})")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Conversational Mood-Aware MAGRS")
    p.add_argument("--data-dir", default="data")
    p.add_argument("--output-dir", default="outputs_local")
    p.add_argument("--items-file", default="australian_users_items.json.gz")
    p.add_argument("--reviews-file", default="australian_user_reviews.json.gz")

    sub = p.add_subparsers(dest="command", required=True)

    sub.add_parser("build", help="preprocess raw data into base artifacts")
    sub.add_parser("embed", help="build local SBERT game embeddings + mood profiles")

    t = sub.add_parser("train", help="train the linear projector W (InfoNCE)")
    t.add_argument("--out-dim", type=int, default=128)
    t.add_argument("--tau", type=float, default=0.15)
    t.add_argument("--epochs", type=int, default=30)
    t.add_argument("--batch-size", type=int, default=2048)
    t.add_argument("--n-neg", type=int, default=512)
    t.add_argument("--lr", type=float, default=1e-3)

    e = sub.add_parser("eval", help="run sliced conversational evaluation")
    e.add_argument("--n-users", type=int, default=1000)

    c = sub.add_parser("chat", help="offline demo for a typed intention sentence")
    c.add_argument("--intention", default="something relaxing and cozy to unwind with")
    c.add_argument("--user-id", default=None)
    c.add_argument("--topk", type=int, default=10)
    c.add_argument("--alpha", type=float, default=0.4)

    return p


def main() -> None:
    args = build_parser().parse_args()
    dispatch = {
        "build": cmd_build,
        "embed": cmd_embed,
        "train": cmd_train,
        "eval": cmd_eval,
        "chat": cmd_chat,
    }
    dispatch[args.command](args)


if __name__ == "__main__":
    main()
