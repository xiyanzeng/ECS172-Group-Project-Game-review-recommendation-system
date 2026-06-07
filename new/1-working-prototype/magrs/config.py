"""Shared configuration: paths, filenames, and mood vocabulary.

Centralizing this keeps every module pointed at the same artifacts and avoids
magic strings scattered across the codebase.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

# Local SBERT backbone (free, no API key). 384-dim sentence embeddings.
SBERT_MODEL = "all-MiniLM-L6-v2"
EMBED_DIM = 384

# Natural-language description of each mood dimension. Used for zero-shot mood
# profiling of games and for turning a held-out game into an intention sentence.
MOOD_DESCRIPTIONS = {
    "relaxing": "a relaxing calm peaceful game with low stress",
    "competitive": "a competitive intense challenging game requiring skill",
    "scary": "a scary horror game with dark atmosphere and tension",
    "creative": "a creative game with building crafting and exploration",
    "social": "a multiplayer game to play with friends online",
    "funny": "a funny lighthearted humorous game",
    "story": "a story-driven game with deep narrative and characters",
    "action": "a fast-paced action game with combat and shooting",
    "nostalgic": "a retro classic oldschool pixel art game",
    "immersive": "an immersive atmospheric detailed open world game",
}

# Short first-person phrasing per mood for the offline intention simulator,
# so a simulated "user" speaks naturally ("I want ...") instead of reciting
# the classifier description verbatim.
MOOD_PHRASES = {
    "relaxing": "something relaxing and cozy to unwind with",
    "competitive": "a competitive game that really tests my skill",
    "scary": "a scary, tense horror experience",
    "creative": "something creative where I can build and explore",
    "social": "a multiplayer game I can play with friends",
    "funny": "something funny and lighthearted",
    "story": "a deep story-driven game with great characters",
    "action": "fast-paced action with lots of combat",
    "nostalgic": "a nostalgic retro classic",
    "immersive": "an immersive, atmospheric world to get lost in",
}

# Seed keywords kept for backward compatibility / keyword analysis.
MOOD_SEEDS = {
    "relaxing": ["relaxing", "chill", "calm", "peaceful", "casual", "easy"],
    "competitive": ["competitive", "intense", "challenging", "hard", "pvp", "ranked"],
    "scary": ["scary", "horror", "creepy", "dark", "fear", "tense"],
    "creative": ["creative", "building", "sandbox", "craft", "design", "explore"],
    "social": ["multiplayer", "friends", "coop", "team", "online", "community"],
    "funny": ["funny", "humor", "laugh", "silly", "fun", "lighthearted"],
    "story": ["story", "narrative", "plot", "character", "emotional", "lore"],
    "action": ["action", "fast", "combat", "shooting", "fighting", "adrenaline"],
    "nostalgic": ["retro", "classic", "pixel", "oldschool", "nostalgic", "vintage"],
    "immersive": ["immersive", "atmospheric", "realistic", "detailed", "beautiful", "deep"],
}


@dataclass
class Paths:
    """Filesystem layout for inputs and generated artifacts."""

    data_dir: Path
    output_dir: Path
    items_file: Path
    reviews_file: Path

    @classmethod
    def create(
        cls,
        data_dir: str = "data",
        output_dir: str = "outputs_local",
        items_file: str = "australian_users_items.json.gz",
        reviews_file: str = "australian_user_reviews.json.gz",
    ) -> "Paths":
        data = Path(data_dir)
        return cls(
            data_dir=data.resolve(),
            output_dir=Path(output_dir).resolve(),
            items_file=(data / items_file).resolve(),
            reviews_file=(data / reviews_file).resolve(),
        )

    # Generated artifact paths -------------------------------------------------
    @property
    def users_items_csv(self) -> Path:
        return self.output_dir / "users_items.csv"

    @property
    def user_reviews_csv(self) -> Path:
        return self.output_dir / "user_reviews.csv"

    @property
    def game_reviews_csv(self) -> Path:
        return self.output_dir / "game_reviews.csv"

    @property
    def game_ids_csv(self) -> Path:
        return self.output_dir / "game_ids.csv"

    @property
    def mood_keywords_json(self) -> Path:
        return self.output_dir / "mood_keywords.json"

    @property
    def game_mood_profiles_json(self) -> Path:
        return self.output_dir / "game_mood_profiles.json"

    @property
    def tfidf_pkl(self) -> Path:
        return self.output_dir / "tfidf.pkl"

    @property
    def baseline_pkl(self) -> Path:
        return self.output_dir / "baseline_data.pkl"

    @property
    def game_embeddings_npy(self) -> Path:
        return self.output_dir / "game_embeddings.npy"

    @property
    def projector_pt(self) -> Path:
        return self.output_dir / "projector.pt"

    @property
    def eval_results_csv(self) -> Path:
        return self.output_dir / "evaluation_results.csv"

    @property
    def ablation_alpha_csv(self) -> Path:
        return self.output_dir / "ablation_alpha.csv"

    @property
    def sensitivity_csv(self) -> Path:
        return self.output_dir / "eval_mood_sensitivity.csv"

    @property
    def plots_png(self) -> Path:
        return self.output_dir / "magrs_plots.png"
