"""Fit one Elo per bot level from the calibration games (anchors fixed at their nominal Elo).

Method: maximum likelihood with the Elo formula  E = 1 / (1 + 10^((R_opponent - R_me)/400)).
Then a monotone (non-decreasing) fix, since a higher level should never be rated lower.

Run from the repo root:   python experiments/fit_elo.py [path/to/elo_games.csv]
"""
import csv
import json
import os
import sys

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from modeling.elo import ELO_MAP_PATH

path = sys.argv[1] if len(sys.argv) > 1 else "experiments/results/elo_games.csv"
rows = list(csv.DictReader(open(path)))
players = sorted({r["white"] for r in rows} | {r["black"] for r in rows})
levels = sorted(int(p[1:]) for p in players if p[0] == "L")
anchors = {p: float(p[1:]) for p in players if p[0] == "A"}
idx = {p: i for i, p in enumerate(players)}

I = np.array([idx[r["white"]] for r in rows])
J = np.array([idx[r["black"]] for r in rows])
S = np.array([float(r["score_white"]) for r in rows])

R = np.full(len(players), 1500.0)
for p, e in anchors.items():
    R[idx[p]] = e                                         # anchors stay fixed
free = [idx[f"L{l}"] for l in levels]
GRID = np.arange(100, 3401, 10.0)


def expected(ri, rj):
    return 1.0 / (1.0 + 10.0 ** ((rj - ri) / 400.0))


def loglik_for(player, candidates):
    """Log-likelihood of that player's games for each candidate rating (others fixed)."""
    out = np.zeros(len(candidates))
    for mask, as_white in ((I == player, True), (J == player, False)):
        opp = (J if as_white else I)[mask]
        score = S[mask] if as_white else 1.0 - S[mask]
        E = np.clip(expected(candidates[:, None], R[opp][None, :]), 1e-6, 1 - 1e-6)
        out += (score[None, :] * np.log(E) + (1 - score[None, :]) * np.log(1 - E)).sum(axis=1)
    return out


for _ in range(8):                                        # coordinate ascent, a few sweeps
    for p in free:
        R[p] = GRID[np.argmax(loglik_for(p, GRID))]

# approximate standard error from the Fisher information of each level's games
k = (np.log(10) / 400.0) ** 2
se = {}
for l in levels:
    p = idx[f"L{l}"]
    info = 0.0
    for mask, as_white in ((I == p, True), (J == p, False)):
        opp = (J if as_white else I)[mask]
        E = np.clip(expected(R[p], R[opp]), 1e-6, 1 - 1e-6)
        info += k * np.sum(E * (1 - E))
    se[l] = 1.0 / np.sqrt(info) if info > 0 else float("nan")

raw = np.array([R[idx[f"L{l}"]] for l in levels])


def monotone(y):
    """Pool-adjacent-violators: the closest non-decreasing sequence."""
    blocks = []                                           # each block = [mean, size]
    for v in y:
        blocks.append([float(v), 1])
        while len(blocks) > 1 and blocks[-2][0] > blocks[-1][0]:
            v2, n2 = blocks.pop()
            v1, n1 = blocks.pop()
            blocks.append([(v1 * n1 + v2 * n2) / (n1 + n2), n1 + n2])
    return np.array([v for v, n in blocks for _ in range(n)])


smooth = monotone(raw)

n_games = {l: int(np.sum((I == idx[f"L{l}"]) | (J == idx[f"L{l}"]))) for l in levels}
print(f"{len(rows)} games; anchors (nominal Stockfish UCI_Elo): {sorted(int(a) for a in anchors.values())}\n")
print("level   games   fitted Elo   +- approx   monotone Elo   note")
for n, l in enumerate(levels):
    note = ""
    if raw[n] <= GRID[0] + 1 or raw[n] >= GRID[-1] - 1:
        note = "at the edge of the search range: treat as a bound"
    elif raw[n] < 1320:
        note = "below the lowest anchor (1320): extrapolated through level-vs-level games"
    print(f"{l:5}   {n_games[l]:5}   {raw[n]:10.0f}   {se[l]:9.0f}   {smooth[n]:12.0f}   {note}")

few = [l for l in levels if n_games[l] < 50]
if few:
    print(f"\nWARNING: levels {few} have fewer than 50 games. The calibration run may be incomplete: "
          "re-run calibrate_elo.py before trusting (or committing) this table.")

with open(ELO_MAP_PATH, "w") as f:
    json.dump({"level_points": levels, "elo": [round(float(x)) for x in smooth],
               "se": [round(float(se[l])) for l in levels], "n_games": len(rows),
               "anchors": sorted(int(a) for a in anchors.values()),
               "note": "Elo on Stockfish's UCI_Elo scale; anchors played at short time per move"}, f)
print(f"\nSaved {ELO_MAP_PATH}")