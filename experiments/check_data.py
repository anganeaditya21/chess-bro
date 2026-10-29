"""Sanity-check the generated data: do the levels look different, and does position type matter?

Run from the repo root:   python experiments/check_data.py [path/to/moves.csv]
"""
import sys
import pandas as pd

path = sys.argv[1] if len(sys.argv) > 1 else "experiments/results/moves.csv"
df = pd.read_csv(path)
df["ptype"] = df["win_best"].apply(lambda w: "balanced" if 10 <= w <= 90 else "decided")

print(f"{len(df)} moves from {df['game_id'].nunique()} games\n")

print("Share of moves in decided positions (win chance before the move outside 10-90%):")
print(f"  {(df['ptype'] == 'decided').mean():.0%} of all moves\n")

rows = []
for level, g in df.groupby("level"):
    bal, dec = g[g["ptype"] == "balanced"], g[g["ptype"] == "decided"]
    rows.append({
        "level": level, "moves": len(g),
        "avg CPL (all)": round(g["cpl"].clip(upper=300).mean(), 1),
        "avg CPL balanced": round(bal["cpl"].clip(upper=300).mean(), 1) if len(bal) else None,
        "avg CPL decided": round(dec["cpl"].clip(upper=300).mean(), 1) if len(dec) else None,
        "%best+good (bal.)": round(100 * bal["label"].isin(["best", "good"]).mean(), 1) if len(bal) else None,
        "%blunder (bal.)": round(100 * (bal["label"] == "blunder").mean(), 1) if len(bal) else None,
    })
print(pd.DataFrame(rows).to_string(index=False))