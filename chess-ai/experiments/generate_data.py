"""Play simulated games between human-like bots of known level and log every move.

Run from the repo root:   python experiments/generate_data.py --games 10 --workers 4
"""
import argparse
import csv
import multiprocessing as mp
import os
import random
import sys
import time

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import STOCKFISH_PATH

import chess
import chess.engine
from engine.analysis import analyse_move, position_eval
from engine.humanlike import choose_move, N_LEVELS

OPENING_PLIES = 6        # random opening, NOT recorded (the estimator skips these plies too)
MAX_PLIES = 100          # stop very long games

FIELDS = ["game_id", "level", "color", "ply", "legal_moves", "win_best", "best_eval",
          "cpl", "win_loss", "label"]


def random_opening(eng, rng):
    """6 random plies, accepted only if the position is roughly balanced."""
    for _ in range(30):
        b = chess.Board()
        for _ in range(OPENING_PLIES):
            b.push(rng.choice(list(b.legal_moves)))
            if b.is_game_over():
                break
        if not b.is_game_over() and abs(position_eval(eng, b)["cp"]) <= 150:
            return b
    return chess.Board()


def play_game(job):
    game_id, level_w, level_b, seed = job
    rng = random.Random(seed)
    rows = []
    with chess.engine.SimpleEngine.popen_uci(STOCKFISH_PATH) as eng:
        eng.configure({"Hash": 16, "Threads": 1})
        board = random_opening(eng, rng)
        while not board.is_game_over() and board.ply() < MAX_PLIES:
            level = level_w if board.turn == chess.WHITE else level_b
            move = choose_move(eng, board, level, rng)
            a = analyse_move(eng, board, move)          # SAME judge as the live website
            rows.append({
                "game_id": game_id, "level": level, "color": a["color"], "ply": a["ply"],
                "legal_moves": board.legal_moves.count(), "win_best": a["win_best"],
                "best_eval": a["best_eval"], "cpl": a["cpl"], "win_loss": a["win_loss"],
                "label": a["label"],
            })
            board.push(move)
    return rows


def make_jobs(games_per_level, seed):
    rng = random.Random(seed)
    jobs, gid = [], 0
    for _ in range(games_per_level):
        for level in range(N_LEVELS):
            opp = min(N_LEVELS - 1, max(0, level + rng.choice([-2, -1, 0, 1, 2])))
            white, black = (level, opp) if rng.random() < 0.5 else (opp, level)
            jobs.append((gid, white, black, rng.randrange(10**9)))
            gid += 1
    return jobs


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--games", type=int, default=10, help="games per level")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="experiments/results/moves.csv")
    args = ap.parse_args()

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    jobs = make_jobs(args.games, args.seed)
    print(f"{len(jobs)} games, {args.workers} workers -> {args.out}")
    t0, done, n_rows = time.time(), 0, 0
    with open(args.out, "w", newline="") as f, mp.Pool(args.workers) as pool:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        for rows in pool.imap_unordered(play_game, jobs):
            w.writerows(rows)
            f.flush()
            done += 1
            n_rows += len(rows)
            if done % 5 == 0 or done == len(jobs):
                print(f"  {done}/{len(jobs)} games, {n_rows} moves, {time.time() - t0:.0f}s")
    print("Done.")