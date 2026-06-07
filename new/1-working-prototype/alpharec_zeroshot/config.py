"""Paths and defaults for the AlphaRec zero-shot demo."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

# Repo root = parent of this package
REPO_ROOT = Path(__file__).resolve().parent.parent

SBERT_MODEL = "all-MiniLM-L6-v2"
EMBED_DIM = 384

DEFAULT_ALPHA = 0.4
DEFAULT_TOP_K = 5
MIN_POSITIVE_HISTORY = 3

# Example mood prompts for the notebook / quick demos
EXAMPLE_MOODS = [
    "I need a fast-paced action game to blow off steam",
    "something relaxing and cozy to unwind with",
    "a scary, tense horror experience",
    "a deep story-driven game with great characters",
]

POS_WEIGHT = 0.7
NEG_WEIGHT = 0.3


@dataclass(frozen=True)
class Paths:
    """Filesystem layout: reads shared artifacts from outputs_local/."""

    repo_root: Path
    output_dir: Path
    game_reviews_csv: Path
    game_ids_csv: Path
    game_embeddings_npy: Path
    user_reviews_csv: Path

    @classmethod
    def create(
        cls,
        repo_root: Path | str | None = None,
        output_dir: str = "outputs_local",
    ) -> "Paths":
        root = Path(repo_root) if repo_root else REPO_ROOT
        out = (root / output_dir).resolve()
        return cls(
            repo_root=root.resolve(),
            output_dir=out,
            game_reviews_csv=out / "game_reviews.csv",
            game_ids_csv=out / "game_ids.csv",
            game_embeddings_npy=out / "game_embeddings.npy",
            user_reviews_csv=out / "user_reviews.csv",
        )
