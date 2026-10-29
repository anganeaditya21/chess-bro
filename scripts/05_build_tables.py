"""Fit the probability tables on ALL simulated games and save them to modeling/tables.json.

Run from the repo root:   python scripts/05_build_tables.py [path/to/moves.csv]
"""
import json
import os
import sys

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import pandas as pd
from modeling.bayes_net import QUALITY_EDGES, TABLES_PATH, fit_tables

path = sys.argv[1] if len(sys.argv) > 1 else "experiments/results/moves.csv"
df = pd.read_csv(path)
tables = fit_tables(df)

with open(TABLES_PATH, "w") as f:
    json.dump({"tables": tables.tolist(), "quality_edges": QUALITY_EDGES, "ptype_edges": [10, 90],
               "n_moves": int(len(df)), "n_games": int(df["game_id"].nunique())}, f)

print(f"Saved {TABLES_PATH}  ({len(df)} moves, {df['game_id'].nunique()} games)")
print("\nP(near-best move | level), by position type (columns = level 0..9):")
for i, name in enumerate(["losing  ", "balanced", "winning "]):
    print(f"  {name}", "  ".join(f"{tables[l, i, 0] + tables[l, i, 1]:.2f}" for l in range(10)))