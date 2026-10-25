"""Bayesian-network estimator of a player's LEVEL (0-9) from move quality and position type.

Network:    Level ---> MoveQuality <--- PositionType      (PositionType is always observed)

The probability tables P(MoveQuality | Level, PositionType) are MEASURED by counting moves
in the simulated games, instead of being guessed.
"""
import numpy as np

N_LEVELS = 10
QUALITY_EDGES = [0.5, 2, 5, 10, 20]       # win-chance points lost by the move -> 6 quality bins
N_QUALITY = len(QUALITY_EDGES) + 1
N_PTYPE = 3                               # 0 = losing, 1 = balanced, 2 = winning


def quality_bin(win_loss):
    """0 = (almost) best ... 5 = blunder. Based on win-chance points lost."""
    return int(np.searchsorted(QUALITY_EDGES, win_loss, side="right"))


def ptype_bin(win_best):
    """Position type from the mover's win chance BEFORE the move (best play)."""
    if win_best < 10:
        return 0
    if win_best > 90:
        return 2
    return 1


def bins_from_df(df):
    q = df["win_loss"].apply(quality_bin).to_numpy()
    p = df["win_best"].apply(ptype_bin).to_numpy()
    return q, p


def fit_tables(df, alpha=1.0):
    """P(quality | level, ptype), shape (10, 3, 6). alpha = smoothing so no cell is ever 0."""
    q, p = bins_from_df(df)
    counts = np.full((N_LEVELS, N_PTYPE, N_QUALITY), float(alpha))
    np.add.at(counts, (df["level"].to_numpy(), p, q), 1)
    return counts / counts.sum(axis=2, keepdims=True)


class BayesNetEstimator:
    """Live estimator: call update() after each of the player's moves."""

    def __init__(self, tables, prior=None):
        self.log_tables = np.log(tables)
        self.logp = np.log(np.full(N_LEVELS, 1.0 / N_LEVELS) if prior is None else np.asarray(prior))
        self.n_used = 0

    def update(self, win_loss, win_best):
        self.logp = self.logp + self.log_tables[:, ptype_bin(win_best), quality_bin(win_loss)]
        self.logp -= self.logp.max()
        self.n_used += 1

    def posterior(self):
        p = np.exp(self.logp)
        return p / p.sum()

    def summary(self):
        p = self.posterior()
        levels = np.arange(N_LEVELS)
        mean = float(np.sum(levels * p))
        sd = float(np.sqrt(np.sum(p * (levels - mean) ** 2)))
        return {"mean": round(mean, 2), "sd": round(sd, 2), "map": int(np.argmax(p)),
                "moves_used": self.n_used}