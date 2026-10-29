"""Tune the Bayesian-network estimator on held-out games (5-fold CV, split by game).

 Test 1: is the displayed 80% range honest?  (coverage) and which 'temper' is best?
 Test 2: how much does a starting-level prior help (or hurt) when the chosen level is right/wrong?

Run from the repo root:   python experiments/tune_estimator.py [path/to/moves.csv]
"""
import os
import sys

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import pandas as pd
from modeling.bayes_net import N_LEVELS, bins_from_df, fit_tables

path = sys.argv[1] if len(sys.argv) > 1 else "experiments/results/moves.csv"
df = pd.read_csv(path)
df["q"], df["p"] = bins_from_df(df)
CHECK = [10, 20, 40]
LEVELS = np.arange(N_LEVELS)


def make_prior(center, sd=1.5, flat=0.10):
    """Bump around the chosen level + 10% flat, so a wrong choice can still be corrected."""
    if center is None:
        return np.full(N_LEVELS, 1.0 / N_LEVELS)
    bump = np.exp(-0.5 * ((LEVELS - center) / sd) ** 2)
    bump /= bump.sum()
    return (1 - flat) * bump + flat / N_LEVELS


def run_sequence(tables, seq, prior, temper):
    """Posterior after each move -> list of (mean, lo, hi)."""
    logt = np.log(tables)
    logp = np.log(prior)
    out = []
    for r in seq.itertuples():
        logp = logp + temper * logt[:, r.p, r.q]
        logp = logp - logp.max()
        p = np.exp(logp)
        p /= p.sum()
        cdf = np.cumsum(p)
        lo = int(np.searchsorted(cdf, 0.10))
        hi = int(min(np.searchsorted(cdf, 0.90), N_LEVELS - 1))
        out.append((float(p @ LEVELS), lo, hi))
    return out


rng = np.random.default_rng(0)
games = df["game_id"].unique()
rng.shuffle(games)
folds = np.array_split(games, 5)

# ---------------- Test 1: temper and coverage (flat prior) -----------------------------
TEMPERS = [1.0, 0.7, 0.5, 0.35]
t1 = {t: {n: {"err": [], "cover": [], "width": []} for n in CHECK} for t in TEMPERS}
# ---------------- Test 2: starting-level prior ------------------------------------------
T2_TEMPER = 1.0
OFFSETS = [("no prior (flat)", None), ("chosen level correct", 0), ("off by 2 levels", 2), ("off by 4 levels", 4)]
t2 = {name: {n: [] for n in CHECK} for name, _ in OFFSETS}

for tg in folds:
    test = df[df["game_id"].isin(tg)]
    train = df[~df["game_id"].isin(tg)]
    tables = fit_tables(train)
    for (gid, color), seq in test.groupby(["game_id", "color"]):
        seq = seq.sort_values("ply")
        true = int(seq["level"].iloc[0])
        flat = make_prior(None)
        for t in TEMPERS:
            res = run_sequence(tables, seq, flat, t)
            for n in CHECK:
                if len(res) >= n:
                    m, lo, hi = res[n - 1]
                    t1[t][n]["err"].append(abs(m - true))
                    t1[t][n]["cover"].append(lo <= true <= hi)
                    t1[t][n]["width"].append(hi - lo + 1)
        for name, off in OFFSETS:
            if off is None:
                prior = flat
            else:
                sign = 1 if (gid + (color == "white")) % 2 == 0 else -1     # deterministic "random" sign
                chosen = int(np.clip(true + sign * off, 0, N_LEVELS - 1))
                prior = make_prior(chosen)
            res = run_sequence(tables, seq, prior, T2_TEMPER)
            for n in CHECK:
                if len(res) >= n:
                    t2[name][n].append(abs(res[n - 1][0] - true))

print("TEST 1: honesty of the 80% range (flat prior). Target coverage = 80%.")
print(f"{'temper':8}" + "".join(f"   n={n}: MAE / coverage / width" for n in CHECK))
for t in TEMPERS:
    cells = [f"   {np.mean(t1[t][n]['err']):.2f} / {100 * np.mean(t1[t][n]['cover']):3.0f}% / {np.mean(t1[t][n]['width']):.1f}      "
             for n in CHECK]
    print(f"{t:<8}" + "".join(cells))

print(f"\nTEST 2: value of a starting-level prior (temper {T2_TEMPER}). MAE in levels, lower is better.")
print(f"{'prior':24}" + "".join(f"  n={n:<3}" for n in CHECK))
for name, _ in OFFSETS:
    print(f"{name:24}" + "".join(f"  {np.mean(t2[name][n]):5.2f}" for n in CHECK))