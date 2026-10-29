"""Turn the simulation log into report tables (mean with 95% bootstrap confidence intervals).

Run from the repo root:   python experiments/analyze_simulation.py [path/to/sim_moves.csv]
"""
import sys

import numpy as np
import pandas as pd

path = sys.argv[1] if len(sys.argv) > 1 else "experiments/results/sim_moves.csv"
df = pd.read_csv(path)
rng = np.random.default_rng(0)
BAND, MAX_STEP = 2.0, 0.5
ORDER = ["fixed", "ifelse", "fuzzy_centroid", "fuzzy_mom"]


def boot(values, n=2000):
    v = np.asarray([x for x in values if not pd.isna(x)], dtype=float)
    if len(v) == 0:
        return float("nan"), float("nan"), float("nan")
    means = rng.choice(v, size=(n, len(v)), replace=True).mean(axis=1)
    return v.mean(), np.percentile(means, 2.5), np.percentile(means, 97.5)


def fmt(t, d=2):
    m, lo, hi = t
    return f"{m:.{d}f} [{lo:.{d}f}, {hi:.{d}f}]"


def diff_ci(a, b, n=2000):
    a = np.asarray([x for x in a if not pd.isna(x)], float)
    b = np.asarray([x for x in b if not pd.isna(x)], float)
    if len(a) == 0 or len(b) == 0:
        return float("nan"), float("nan"), float("nan")
    d = rng.choice(a, (n, len(a))).mean(1) - rng.choice(b, (n, len(b))).mean(1)
    return a.mean() - b.mean(), np.percentile(d, 2.5), np.percentile(d, 97.5)


def per_game(g):
    g = g.sort_values("move_idx")
    bot, human, est = g["bot_level"].to_numpy(), g["human_level"].to_numpy(), g["est_mean"].to_numpy()
    d = np.diff(bot)
    nz = d[np.abs(d) > 1e-9]
    out = {
        "score": g["score"].iloc[0],
        "n_moves": len(g),
        "step_mean": np.abs(d).mean() if len(d) else 0.0,
        "reversals": int(np.sum(np.sign(nz[1:]) != np.sign(nz[:-1]))) if len(nz) > 1 else 0,
        "max_step": np.abs(d).max() if len(d) else 0.0,
        "band_violation": bool(np.any(np.abs(bot - g["chosen"].iloc[0]) > BAND + 1e-6)),
        "start_gap": g["chosen"].iloc[0] - human[0],
        "track_err": np.abs(bot[15:] - human[15:]).mean() if len(g) > 15 else np.nan,
        "est_err10": abs(est[9] - human[9]) if len(g) >= 10 else np.nan,
        "est_err20": abs(est[19] - human[19]) if len(g) >= 20 else np.nan,
        "est_err40": abs(est[39] - human[39]) if len(g) >= 40 else np.nan,
        "bot_at_19": bot[19] if len(g) > 19 else np.nan,
        "bot_at_39": bot[39] if len(g) > 39 else np.nan,
    }
    after = np.where((np.arange(len(g)) >= 20) & (np.abs(bot - 5.0) <= 1.0))[0]      # switch scenario target = 5
    out["recovery"] = (after[0] - 20) if len(after) else np.nan
    return out


keys = ["exp", "method", "scenario", "chosen", "game_id"]
records = []
for key, g in df.groupby(keys):
    rec = per_game(g)
    rec.update(dict(zip(keys, key)))
    records.append(rec)
games = pd.DataFrame(records)
main = games[games["exp"] == "main"].copy()
main["start"] = np.where(main["start_gap"] < 0, "start too low", np.where(main["start_gap"] > 0, "start too high", "start right"))

print(f"{len(df)} logged moves, {len(games)} games "
      f"({(games['exp'] == 'main').sum()} main, {(games['exp'] == 'switch').sum()} switch)\n")

if len(main):
    print("=== MAIN EXPERIMENT: static players ===\n")
    print("1) How close does the bot get to the player's true level? (mean |bot level - true level|, "
          "moves 15 on; lower is better)")
    print(f"{'method':16} {'all games':26} " + " ".join(f"{s:>26}" for s in ["start too low", "start right", "start too high"]))
    for m in ORDER:
        g = main[main["method"] == m]
        if not len(g):
            continue
        cells = [fmt(boot(g[g["start"] == s]["track_err"])) if (g["start"] == s).any() else "-" for s in
                 ["start too low", "start right", "start too high"]]
        print(f"{m:16} {fmt(boot(g['track_err'])):26} " + " ".join(f"{c:>26}" for c in cells))
    print("\n   difference vs fixed bot, all games (negative = closer to the player's level):")
    base = main[main["method"] == "fixed"]["track_err"]
    for m in ORDER[1:]:
        if (main["method"] == m).any():
            print(f"   {m:16} {fmt(diff_ci(main[main['method'] == m]['track_err'], base))}")

    print("\n2) Player's score against the bot (0.5 = perfectly balanced), by how well they chose their start level:")
    print(f"{'method':16} " + " ".join(f"{s:>22}" for s in ["start too low", "start right", "start too high"]))
    for m in ORDER:
        g = main[main["method"] == m]
        if not len(g):
            continue
        cells = [f"{g[g['start'] == s]['score'].mean():.2f} (n={int((g['start'] == s).sum())})"
                 if (g["start"] == s).any() else "-" for s in ["start too low", "start right", "start too high"]]
        print(f"{m:16} " + " ".join(f"{c:>22}" for c in cells))

    print("\n3) Smoothness and safety guards (per game):")
    print(f"{'method':16} {'mean |change| per move':>24} {'direction reversals':>20} {'largest single step':>20} {'band violations':>16}")
    for m in ORDER:
        g = main[main["method"] == m]
        if not len(g):
            continue
        print(f"{m:16} {g['step_mean'].mean():24.3f} {g['reversals'].mean():20.2f} {g['max_step'].max():20.2f} "
              f"{int(g['band_violation'].sum()):16d}")

    print("\n4) Estimator error (|estimated level - true level|, all methods pooled):")
    for col, n in (("est_err10", 10), ("est_err20", 20), ("est_err40", 40)):
        print(f"   after {n:2} moves: {fmt(boot(main[col]))}   ({main[col].notna().sum()} games long enough)")

sw = games[games["exp"] == "switch"]
if len(sw):
    print("\n=== SWITCH EXPERIMENT: level 2 for 20 moves, then level 5 (chosen level 3, so both are inside the band) ===")
    print(f"{'method':16} {'games':>6} {'avg human moves':>16} {'bot level @ move 20':>20} {'bot level @ move 40':>20} "
          f"{'recovered (within 1 of 5)':>26} {'moves to recover':>17}")
    for m in ORDER:
        g = sw[sw["method"] == m]
        if not len(g):
            continue
        rec = g["recovery"].notna().mean() * 100
        at40 = f"{g['bot_at_39'].mean():.2f} (n={int(g['bot_at_39'].notna().sum())})" if g["bot_at_39"].notna().any() else "game ended first"
        print(f"{m:16} {len(g):6d} {g['n_moves'].mean():16.1f} {g['bot_at_19'].mean():20.2f} {at40:>20} "
              f"{rec:25.0f}% {g['recovery'].mean():17.1f}")
    print("   ('moves to recover' only counts games that did recover; the strong half of the game can end early)")
