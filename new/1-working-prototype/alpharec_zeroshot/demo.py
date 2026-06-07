"""Interactive AlphaRec zero-shot demo (Path B) — run with: python -m alpharec_zeroshot"""

from __future__ import annotations

import argparse

import matplotlib.pyplot as plt
import numpy as np

from .catalog import load_catalog, rebuild_catalog
from .config import DEFAULT_ALPHA, DEFAULT_TOP_K, EXAMPLE_MOODS, Paths
from .profiles import (
    build_user_vector,
    history_game_names,
    load_positive_history,
    pick_demo_user,
)
from .recommend import (
    build_query_vector,
    embed_intention,
    recommend,
    recommend_from_mood,
)


def _print_recs(title: str, recs, alpha: float | None = None) -> None:
    print(f"\n{title}")
    if alpha is not None:
        print(f"  α = {alpha}  →  ẽ = (1-α)e_u^(0) + α·e_intention")
    for i, r in enumerate(recs, 1):
        print(f"  {i}. {r.game_name:<50}  sim={r.score:.4f}")


def run_demo(
    mood: str,
    alpha: float = DEFAULT_ALPHA,
    top_k: int = DEFAULT_TOP_K,
    user_id: str | None = None,
    cold_only: bool = False,
    sweep: bool = False,
    rebuild: bool = False,
    output_dir: str = "outputs_local",
) -> None:
    paths = Paths.create(output_dir=output_dir)
    if rebuild:
        catalog = rebuild_catalog(paths)
    else:
        catalog = load_catalog(paths)

    print("=" * 60)
    print("AlphaRec Zero-Shot Demo (EMB-KNN, Path B)")
    print("=" * 60)
    print(f"Catalog: {catalog.n_games} games × {catalog.dim}-dim vectors")
    print(f"Artifacts: {paths.output_dir}")
    print("\nSample titles:")
    for gid in catalog.game_ids[:5]:
        print(f"  - {catalog.gameid2name[gid]}")

    print(f'\nMood / intention: "{mood}"')
    e_intention = embed_intention(mood)
    print(f"e_intention: shape={e_intention.shape}, L2={np.linalg.norm(e_intention):.4f}")

    history_map = load_positive_history(paths)
    demo_user = user_id or pick_demo_user(history_map, catalog)
    in_catalog: set[str] = set()
    e_history = np.zeros(catalog.dim, dtype=np.float32)

    if not cold_only and demo_user and demo_user in history_map:
        user_history = history_map[demo_user]
        in_catalog = {g for g in user_history if g in catalog.gameid2row}
        e_history = build_user_vector(in_catalog, catalog)
        print(f"\nWarm user: {demo_user}  ({len(in_catalog)} positive games in catalog)")
        print(f"e_u^(0) L2 norm: {np.linalg.norm(e_history):.4f}")
        print("Games they liked (sample):")
        for name in history_game_names(in_catalog, catalog, limit=8):
            print(f"  - {name}")

        query = build_query_vector(e_history, mood, alpha)
        warm_recs = recommend(query, catalog, k=top_k, exclude=in_catalog)
        _print_recs(f"Top-{top_k} warm recommendations (history excluded)", warm_recs, alpha)
    elif cold_only:
        print("\n(Skipping warm path — --cold-only)")
    else:
        print("\nNo warm user found; showing cold start only.")

    cold_recs = recommend_from_mood(
        catalog, mood, e_history=None, alpha=1.0, k=top_k
    )
    _print_recs(f"Top-{top_k} cold start (α=1, pure mood)", cold_recs, alpha=1.0)

    if sweep and not cold_only and np.linalg.norm(e_history) > 1e-9:
        alphas = np.linspace(0, 1, 11)
        top1_names: list[str] = []
        top1_scores: list[float] = []
        for a in alphas:
            recs_a = recommend_from_mood(
                catalog,
                mood,
                e_history=e_history,
                alpha=float(a),
                k=1,
                exclude=in_catalog,
            )
            if recs_a:
                top1_names.append(recs_a[0].game_name[:28])
                top1_scores.append(recs_a[0].score)
            else:
                top1_names.append("(none)")
                top1_scores.append(0.0)

        fig, ax = plt.subplots(figsize=(10, 4))
        ax.plot(alphas, top1_scores, "o-", color="#2563eb", linewidth=2)
        ax.set_xlabel("α (intention weight)")
        ax.set_ylabel("Top-1 cosine similarity")
        ax.set_title(f"Alpha sweep — top-1 vs α\n{mood[:50]}...")
        ax.axvline(alpha, color="#94a3b8", linestyle="--", label=f"default α={alpha}")
        ax.legend()
        ax.grid(True, alpha=0.3)
        plt.tight_layout()
        out_plot = paths.output_dir / "alpharec_alpha_sweep.png"
        plt.savefig(out_plot, dpi=120)
        plt.close()
        print(f"\nAlpha sweep plot saved -> {out_plot}")
        print("Top-1 title at each α:")
        for a, name in zip(alphas, top1_names):
            print(f"  α={a:.1f}  →  {name}")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="AlphaRec EMB-KNN zero-shot game recommender (Path B)",
    )
    parser.add_argument(
        "--mood",
        default=EXAMPLE_MOODS[0],
        help="Intention / mood sentence to embed",
    )
    parser.add_argument("--alpha", type=float, default=DEFAULT_ALPHA)
    parser.add_argument("--topk", type=int, default=DEFAULT_TOP_K)
    parser.add_argument("--user-id", default=None, help="Steam user id for warm start")
    parser.add_argument("--cold-only", action="store_true", help="Skip warm path")
    parser.add_argument("--sweep", action="store_true", help="Save alpha sweep plot")
    parser.add_argument("--rebuild", action="store_true", help="Re-embed catalog from scratch")
    parser.add_argument("--output-dir", default="outputs_local")
    args = parser.parse_args(argv)

    run_demo(
        mood=args.mood,
        alpha=args.alpha,
        top_k=args.topk,
        user_id=args.user_id,
        cold_only=args.cold_only,
        sweep=args.sweep,
        rebuild=args.rebuild,
        output_dir=args.output_dir,
    )


if __name__ == "__main__":
    main()
