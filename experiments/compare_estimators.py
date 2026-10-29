"""Compare four ways of estimating a player's LEVEL from their moves, with 5-fold cross-validation.

  A  Exp-CPL grid      : old idea (exponential model of CPL), but calibrated on the data
  B  Naive Bayes       : P(move quality | level), every move counted, position type ignored
  C  Naive Bayes+skip  : like B, but moves in decided positions are skipped (our earlier idea)
  D  Bayesian network  : P(move quality | level, position type)   <-- proposed

Splitting is by GAME, so no game is ever in both training and testing.

Run from the repo root:   python experiments/compare_estimators.py [path/to/moves.csv]
"""
import os
import sys

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import pandas as pd
from modeling.bayes_net import (N_LEVELS, N_PTYPE, N_QUALITY, bins_from_df, fit_tables)

path = sys.argv[1] if len(sys.argv) > 1 else "experiments/results/moves.csv"
CHECKPOINTS = [5, 10, 20, 40]
N_FOLDS = 5
CPL_CAP = 300.0

df = pd.read_csv(path)
df["q"], df["p"] = bins_from_df(df)
print(f"{len(df)} moves, {df['game_id'].nunique()} games\n")

# ---- What does each position type tell us about level? ---------------------------------
print("Share of moves that were near-best (lost < 2 win-chance points), by position type and level:")
near = df.assign(near=(df["win_loss"] < 2)).groupby(["p", "level"])["near"].mean().unstack() * 100
near.index = ["losing   ", "balanced ", "winning  "]
print(near.map(lambda v: "-" if pd.isna(v) else f"{v:.0f}").to_string())   # "-" = no moves in that cell
print()


# ---- Per-move log-likelihood over the 10 levels, for each method ------------------------
def make_models(train):
    tables = fit_tables(train)                                         # D
    pooled = np.zeros((N_LEVELS, N_QUALITY)) + 1.0                     # B and C
    np.add.at(pooled, (train["level"].to_numpy(), train["q"].to_numpy()), 1)
    pooled /= pooled.sum(axis=1, keepdims=True)
    mean_cpl = train.groupby("level")["cpl"].apply(lambda s: s.clip(upper=CPL_CAP).mean()).to_numpy()  # A

    def ll_A(row):
        c = min(row.cpl, CPL_CAP)
        return -np.log(mean_cpl) - c / mean_cpl

    def ll_B(row):
        return np.log(pooled[:, row.q])

    def ll_C(row):
        return np.log(pooled[:, row.q]) if row.p == 1 else np.zeros(N_LEVELS)

    def ll_D(row):
        return np.log(tables[:, row.p, row.q])

    return {"A  Exp-CPL grid": ll_A, "B  Naive Bayes": ll_B,
            "C  Naive Bayes + skip decided": ll_C, "D  Bayesian network": ll_D}


def posterior_means(loglik_fn, seq):
    ll = np.array([loglik_fn(r) for r in seq.itertuples()])           # (moves, levels)
    logp = np.cumsum(ll, axis=0)                                       # flat prior
    logp -= logp.max(axis=1, keepdims=True)
    p = np.exp(logp)
    p /= p.sum(axis=1, keepdims=True)
    return p @ np.arange(N_LEVELS)                                     # expected level after each move


# ---- 5-fold cross-validation by game ------------------------------------------------------
rng = np.random.default_rng(0)
games = df["game_id"].unique()
rng.shuffle(games)
folds = np.array_split(games, N_FOLDS)

errs = {}          # method -> {n -> list of abs errors}
fold_mae20 = {}    # method -> list of per-fold MAE at n=20
for k, test_games in enumerate(folds):
    test = df[df["game_id"].isin(test_games)]
    train = df[~df["game_id"].isin(test_games)]
    models = make_models(train)
    fold_errs = {name: [] for name in models}
    for (gid, color), seq in test.groupby(["game_id", "color"]):
        seq = seq.sort_values("ply")
        true = int(seq["level"].iloc[0])
        for name, fn in models.items():
            path_ = posterior_means(fn, seq)
            for n in CHECKPOINTS:
                if len(path_) >= n:
                    errs.setdefault(name, {}).setdefault(n, []).append(abs(path_[n - 1] - true))
                    if n == 20:
                        fold_errs[name].append(abs(path_[n - 1] - true))
    for name in models:
        fold_mae20.setdefault(name, []).append(np.mean(fold_errs[name]))

# ---- Results -------------------------------------------------------------------------
print("Mean absolute error in LEVELS after n moves (lower is better; 0 = exactly right):")
print(f"{'method':32}" + "".join(f"  n={n:<3}" for n in CHECKPOINTS))
for name in errs:
    print(f"{name:32}" + "".join(f"  {np.mean(errs[name][n]):5.2f}" for n in CHECKPOINTS))

print("\nShare of players estimated within +-1 level after n moves (higher is better):")
print(f"{'method':32}" + "".join(f"  n={n:<3}" for n in CHECKPOINTS))
for name in errs:
    print(f"{name:32}" + "".join(f"  {100 * np.mean(np.array(errs[name][n]) <= 1.0):4.0f}%" for n in CHECKPOINTS))

print("\nSpread across the 5 folds (MAE at n=20, mean +- std):")
for name, v in fold_mae20.items():
    print(f"  {name:32} {np.mean(v):.2f} +- {np.std(v):.2f}")
n_seq = len(errs[next(iter(errs))][CHECKPOINTS[0]])
print(f"\n({n_seq} player-game sequences tested; sequences shorter than n are left out of that column)")