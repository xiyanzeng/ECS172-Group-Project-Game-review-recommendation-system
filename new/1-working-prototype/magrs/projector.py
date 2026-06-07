"""Trainable linear projector ``W`` (linear AlphaRec).

We borrow AlphaRec's idea (paper Sec 2) of a *single linear map* that turns the
frozen SBERT language space into a behavior space, trained with InfoNCE so that
language similarity lands on games people actually co-play.

    e = normalize(W z),   loss = InfoNCE(cos(e_u, e_i+), {cos(e_u, e_i-)}, tau)

Key property exploited downstream: because ``W`` is linear,
``W * mean(z_i) = mean(W z_i)``, so the alpha-blend between history and
intention can be applied before or after ``W`` identically.

A user representation for a (user, held-out item) pair is the mean of the
user's *other* games, computed efficiently from precomputed per-user sums
(leave-one-out), which mirrors how recommendation works at eval time.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Set

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import EMBED_DIM, Paths


class LinearProjector(nn.Module):
    """Single ``nn.Linear(in_dim, out_dim, bias=False)`` — linear only."""

    def __init__(self, in_dim: int = EMBED_DIM, out_dim: int = 128):
        super().__init__()
        self.in_dim = in_dim
        self.out_dim = out_dim
        self.W = nn.Linear(in_dim, out_dim, bias=False)
        nn.init.orthogonal_(self.W.weight)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        """Project then L2-normalize into the behavior space."""
        return F.normalize(self.W(z), dim=-1)


@dataclass
class TrainConfig:
    out_dim: int = 128
    tau: float = 0.15
    epochs: int = 30
    batch_size: int = 2048
    n_neg: int = 512
    lr: float = 1e-3
    weight_decay: float = 1e-5
    min_history: int = 2
    seed: int = 42


def _build_training_pairs(
    user_history: Dict[str, Set[str]],
    gameid2row: Dict[str, int],
    min_history: int,
):
    """Return per-user game-row sums/counts and the list of (user, pos) pairs.

    Only games that have an embedding row are considered.
    """
    user_sum: List[np.ndarray] = []  # filled later, indexed by user slot
    user_rows: List[List[int]] = []
    pair_user: List[int] = []
    pair_pos: List[int] = []

    slot = 0
    for games in user_history.values():
        rows = [gameid2row[g] for g in games if g in gameid2row]
        if len(rows) < min_history:
            continue
        user_rows.append(rows)
        for r in rows:
            pair_user.append(slot)
            pair_pos.append(r)
        slot += 1
    return user_rows, np.asarray(pair_user), np.asarray(pair_pos)


def train_projector(
    embeddings: np.ndarray,
    gameid2row: Dict[str, int],
    user_history: Dict[str, Set[str]],
    cfg: Optional[TrainConfig] = None,
    device: Optional[str] = None,
) -> "ProjectorBundle":
    """Train ``W`` with InfoNCE and return a ready-to-use bundle."""
    cfg = cfg or TrainConfig()
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")

    Z = torch.tensor(embeddings, dtype=torch.float32, device=device)
    Z = F.normalize(Z, dim=-1)
    n_games = Z.shape[0]

    user_rows, pair_user, pair_pos = _build_training_pairs(
        user_history, gameid2row, cfg.min_history
    )
    n_users = len(user_rows)
    if len(pair_pos) == 0:
        raise RuntimeError("No training pairs — check embeddings/history alignment.")

    # Precompute per-user sum of game vectors and counts (for leave-one-out mean).
    user_sum = torch.zeros((n_users, Z.shape[1]), dtype=torch.float32, device=device)
    user_cnt = torch.zeros(n_users, dtype=torch.float32, device=device)
    for u, rows in enumerate(user_rows):
        user_sum[u] = Z[rows].sum(dim=0)
        user_cnt[u] = len(rows)

    pair_user_t = torch.tensor(pair_user, dtype=torch.long, device=device)
    pair_pos_t = torch.tensor(pair_pos, dtype=torch.long, device=device)
    n_pairs = pair_pos_t.shape[0]
    print(
        f"Training projector: {n_users:,} users, {n_pairs:,} (user,game) pairs, "
        f"{n_games:,} games, device={device}"
    )

    model = LinearProjector(in_dim=Z.shape[1], out_dim=cfg.out_dim).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)

    for epoch in range(cfg.epochs):
        model.train()
        perm = torch.randperm(n_pairs, device=device)
        total_loss = 0.0
        n_batches = 0
        for start in range(0, n_pairs, cfg.batch_size):
            idx = perm[start : start + cfg.batch_size]
            u = pair_user_t[idx]
            pos = pair_pos_t[idx]
            b = u.shape[0]

            # Leave-one-out user vector: (sum_u - z_pos) / (count_u - 1).
            z_pos = Z[pos]
            denom = (user_cnt[u] - 1.0).clamp(min=1.0).unsqueeze(1)
            z_u = (user_sum[u] - z_pos) / denom

            e_u = model(z_u)            # (b, d)
            e_pos = model(z_pos)        # (b, d)

            neg_rows = torch.randint(0, n_games, (cfg.n_neg,), device=device)
            e_neg = model(Z[neg_rows])  # (n_neg, d)

            # Candidates = batch positives (in-batch negatives) + sampled negatives.
            cand = torch.cat([e_pos, e_neg], dim=0)        # (b + n_neg, d)
            logits = (e_u @ cand.t()) / cfg.tau            # (b, b + n_neg)
            labels = torch.arange(b, device=device)        # positive is its own column
            loss = F.cross_entropy(logits, labels)

            opt.zero_grad()
            loss.backward()
            opt.step()
            total_loss += float(loss.item())
            n_batches += 1
        if epoch == 0 or (epoch + 1) % 5 == 0 or epoch == cfg.epochs - 1:
            print(f"  epoch {epoch + 1:3d}/{cfg.epochs}  loss={total_loss / n_batches:.4f}")

    W = model.W.weight.detach().cpu().numpy().astype(np.float32)  # (out_dim, in_dim)
    return ProjectorBundle(W=W, tau=cfg.tau, out_dim=cfg.out_dim, in_dim=Z.shape[1])


@dataclass
class ProjectorBundle:
    """Numpy-side projector used by the recommenders (no torch at inference)."""

    W: np.ndarray  # (out_dim, in_dim)
    tau: float
    out_dim: int
    in_dim: int

    def project(self, z: np.ndarray) -> np.ndarray:
        """Project (n, in_dim) or (in_dim,) vectors and L2-normalize rows."""
        single = z.ndim == 1
        z2 = z[None, :] if single else z
        e = z2 @ self.W.T  # (n, out_dim)
        norms = np.linalg.norm(e, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        e = e / norms
        return e[0] if single else e

    def save(self, paths: Paths) -> None:
        torch.save(
            {
                "W": torch.tensor(self.W),
                "tau": self.tau,
                "out_dim": self.out_dim,
                "in_dim": self.in_dim,
            },
            paths.projector_pt,
        )

    @classmethod
    def load(cls, paths: Paths) -> "ProjectorBundle":
        blob = torch.load(paths.projector_pt, map_location="cpu", weights_only=False)
        return cls(
            W=blob["W"].numpy().astype(np.float32),
            tau=float(blob["tau"]),
            out_dim=int(blob["out_dim"]),
            in_dim=int(blob["in_dim"]),
        )
