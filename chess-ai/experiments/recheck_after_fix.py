"""Recheck estimator decisions after fixing engine search bias:
1. DECIDED_WEIGHT: test weights in {1.0, 0.5, 0.25, 0.0} on MAE at n=20 and drift after 30 lost-position moves.
2. Controller "unsure" fuzzy set parameters: median posterior sd at 20 moves (A) and 6 moves (B).

Run from repo root:   python experiments/recheck_after_fix.py [path/to/moves.csv]
"""
import os
import sys

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import pandas as pd
from modeling.bayes_net import (N_LEVELS, bins_from_df, fit_tables, make_prior)

path = sys.argv[1] if len(sys.argv) > 1 else "experiments/results/moves.csv"
df = pd.read_csv(path)
df["q"], df["p"] = bins_from_df(df)
tables = fit_tables(df)
log_tables = np.log(tables)
levels = np.arange(N_LEVELS)

print(f"Loaded {len(df)} moves from {df['game_id'].nunique()} games ({path})\n")

# =========================================================================
# PART 1: DECIDED_WEIGHT EVALUATION
# =========================================================================
print("=== PART 1: DECIDED_WEIGHT Evaluation ===")
weights = [1.0, 0.5, 0.25, 0.0]

# 1a. Mean Absolute Error at n=20
mae_20 = {}
for w in weights:
    errors = []
    for gid, g in df.groupby("game_id"):
        if len(g) < 20:
            continue
        true_level = g["level"].iloc[0]
        logp = np.zeros(N_LEVELS)  # flat prior
        for row in g.iloc[:20].itertuples():
            weight = 1.0 if row.p == 1 else w
            logp += weight * log_tables[:, row.p, row.q]
        logp -= logp.max()
        p_vec = np.exp(logp) / np.exp(logp).sum()
        est = p_vec @ levels
        errors.append(abs(est - true_level))
    mae_20[w] = float(np.mean(errors))

# 1b. Drift after 30 lost-position moves
# A lower-rated player (e.g. Level 2) in a lost position (p=0).
# In lost positions, moves are often natural/near-best (q=0 or q=1).
# We measure drift = (final_est - starting_level) after 30 moves in p=0.
losing_moves = df[df["p"] == 0]
q_dist = losing_moves["q"].value_counts(normalize=True).sort_index()

drifts_empirical = {}
drifts_nearbest = {}
START_LEVEL = 2

for w in weights:
    # Drift using empirical losing-position distribution
    delta_ll_emp = np.zeros(N_LEVELS)
    for q_val, prob in q_dist.items():
        delta_ll_emp += prob * log_tables[:, 0, q_val]
    prior = make_prior(START_LEVEL, sd=1.5, flat=0.10)
    logp = np.log(prior) + 30 * w * delta_ll_emp
    logp -= logp.max()
    p_emp = np.exp(logp) / np.exp(logp).sum()
    drifts_empirical[w] = float(p_emp @ levels - START_LEVEL)

    # Drift under near-best moves (q=0) in lost position
    delta_ll_nb = log_tables[:, 0, 0]
    logp_nb = np.log(prior) + 30 * w * delta_ll_nb
    logp_nb -= logp_nb.max()
    p_nb = np.exp(logp_nb) / np.exp(logp_nb).sum()
    drifts_nearbest[w] = float(p_nb @ levels - START_LEVEL)

ref_mae = mae_20[1.0]
print(f"{'Weight':<8} {'MAE @ n=20':<12} {'Diff vs 1.0':<14} {'Empirical Drift':<18} {'Near-Best Drift':<16} {'Rule Status':<12}")
print("-" * 80)

chosen_weight = 0.25
for w in [0.5, 0.25, 0.0]:
    diff = mae_20[w] - ref_mae
    drift = drifts_empirical[w]
    within_003 = abs(diff) <= 0.03
    drift_ok = drift <= 0.8
    status = "PASS" if (within_003 and drift_ok) else "FAIL"
    print(f"{w:<8.2f} {mae_20[w]:<12.3f} {diff:<+14.3f} {drift:<+18.2f} {drifts_nearbest[w]:<+16.2f} {status:<12}")

print(f"{1.0:<8.2f} {mae_20[1.0]:<12.3f} {0.0:<+14.3f} {drifts_empirical[1.0]:<+18.2f} {drifts_nearbest[1.0]:<+16.2f} {'(reference)':<12}")

# Decision rule check:
diff_25 = mae_20[0.25] - ref_mae
drift_25 = drifts_empirical[0.25]
if abs(diff_25) <= 0.03 and drift_25 <= 0.8:
    decision_weight = 0.25
    reason = "0.25 satisfies |MAE diff| <= 0.03 and drift <= +0.8"
else:
    candidates = [w for w in [0.0, 0.25, 0.5] if abs(mae_20[w] - ref_mae) <= 0.03 and drifts_empirical[w] <= 0.8]
    decision_weight = candidates[0] if candidates else 0.25
    reason = f"picked from candidates {candidates}"

print(f"\nDECIDED_WEIGHT decision: {decision_weight} ({reason})\n")

# =========================================================================
# PART 2: UNCERTAINTY (CONTROLLER 'UNSURE' SET)
# =========================================================================
print("=== PART 2: Uncertainty (Controller 'unsure' Set) ===")
# Compute posterior sd after 6 moves and after 20 moves with starting level prior (chosen level)
sds_6, sds_20 = [], []
for gid, g in df.groupby("game_id"):
    true_level = g["level"].iloc[0]
    prior = make_prior(true_level, sd=1.5, flat=0.10)
    logp = np.log(prior)
    for i, row in enumerate(g.itertuples()):
        weight = 1.0 if row.p == 1 else decision_weight
        logp += weight * log_tables[:, row.p, row.q]
        logp -= logp.max()
        p_vec = np.exp(logp) / np.exp(logp).sum()
        sd = float(np.sqrt(np.sum(p_vec * (levels - p_vec @ levels) ** 2)))
        if i + 1 == 6:
            sds_6.append(sd)
        if i + 1 == 20:
            sds_20.append(sd)

med_sd_20 = float(np.median(sds_20))
med_sd_6 = float(np.median(sds_6))
A = round(med_sd_20 * 20) / 20.0  # round to nearest 0.05
B = round(med_sd_6 * 20) / 20.0   # round to nearest 0.05
if A >= B:
    B = A + 0.05

print(f"Median posterior SD after 20 moves: {med_sd_20:.4f} -> rounded A = {A:.2f}")
print(f"Median posterior SD after 6 moves:  {med_sd_6:.4f} -> rounded B = {B:.2f}")
print(f"Enforcing A < B: {A:.2f} < {B:.2f}: {A < B}")
print(f"\nRecommended controller unsure set:")
print(f'  INPUTS["sd"]["unsure"] = lambda x: trapmf(x, {A:.2f}, {B:.2f}, 3, 3)')

