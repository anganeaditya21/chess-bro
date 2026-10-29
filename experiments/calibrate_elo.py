"""Play calibration games to find the Elo of each bot level.

Players are bot levels ("L3") and Stockfish with a fixed rated strength ("A1320" = UCI_Elo 1320).
Level-vs-level games link the levels to each other; level-vs-anchor games tie them to Elo.

Run from the repo root:   python experiments/calibrate_elo.py --games 8 --workers 4
Then:                     python experiments/fit_elo.py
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
from engine.analysis import position_eval
from engine.humanlike import choose_move, N_LEVELS

ANCHOR_MOVETIME = 0.1    # seconds per anchor move (Stockfish's rating was set at a much slower pace)
OPENING_PLIES = 6
MAX_PLIES = 160          # unfinished games are adjudicated by the engine's evaluation
FIELDS = ["white", "black", "score_white", "plies"]


def random_opening(eng, rng):
    for _ in range(30):
        b = chess.Board()
        for _ in range(OPENING_PLIES):
            b.push(rng.choice(list(b.legal_moves)))
            if b.is_game_over():
                break
        if not b.is_game_over() and abs(position_eval(eng, b)["cp"]) <= 150:
            return b
    return chess.Board()


_MAIN = None       # one full-strength engine per worker process (plays the bot levels, adjudicates)
_ANCHOR = None     # one more per worker: Stockfish with a limited, rated strength


def _start_engines():
    """Runs once per worker process. A long timeout, because a busy Windows PC can start Stockfish slowly."""
    global _MAIN, _ANCHOR
    _MAIN = chess.engine.SimpleEngine.popen_uci(STOCKFISH_PATH, timeout=120)
    _ANCHOR = chess.engine.SimpleEngine.popen_uci(STOCKFISH_PATH, timeout=120)
    for e in (_MAIN, _ANCHOR):
        e.configure({"Hash": 16, "Threads": 1})


def _restart_engines():
    for e in (_MAIN, _ANCHOR):
        try:
            e.close()
        except Exception:
            pass
    _start_engines()


def _play(job):
    white, black, seed = job
    rng = random.Random(seed)
    for e in (_MAIN, _ANCHOR):                                # fresh start for every game
        if "Clear Hash" in e.options:
            e.configure({"Clear Hash": None})
    anchor_elo = next((int(p[1:]) for p in (white, black) if p[0] == "A"), None)
    if anchor_elo:
        _ANCHOR.configure({"UCI_LimitStrength": True, "UCI_Elo": anchor_elo})

    board = random_opening(_MAIN, rng)
    while not board.is_game_over(claim_draw=True) and board.ply() < MAX_PLIES:
        spec = white if board.turn == chess.WHITE else black
        if spec[0] == "L":
            move = choose_move(_MAIN, board, int(spec[1:]), rng)
        else:
            move = _ANCHOR.play(board, chess.engine.Limit(time=ANCHOR_MOVETIME)).move
        board.push(move)

    if board.is_game_over(claim_draw=True):
        result = board.result(claim_draw=True)
    else:
        cp = position_eval(_MAIN, board)["cp"]               # adjudicate
        result = "1-0" if cp > 300 else "0-1" if cp < -300 else "1/2-1/2"
    score = {"1-0": 1.0, "0-1": 0.0, "1/2-1/2": 0.5}[result]
    return {"white": white, "black": black, "score_white": score, "plies": board.ply()}


def play_game(job):
    """Play one game; if an engine hiccups, restart the engines and try again (up to 3 times)."""
    for attempt in range(3):
        try:
            return _play(job)
        except Exception as err:
            print(f"  (engine problem: {type(err).__name__}; restarting, attempt {attempt + 1}/3)", flush=True)
            _restart_engines()
    raise RuntimeError(f"game failed 3 times: {job}")


def make_jobs(levels, anchors, games, max_diff, seed):
    rng = random.Random(seed)
    pairs = [(f"L{a}", f"L{b}") for a in levels for b in levels if a < b and b - a <= max_diff]
    pairs += [(f"L{a}", f"A{e}") for a in levels for e in anchors]
    jobs = []
    for a, b in pairs:
        for g in range(games):
            w, bl = (a, b) if g % 2 == 0 else (b, a)          # alternate colours
            jobs.append((w, bl, rng.randrange(10**9)))
    rng.shuffle(jobs)
    return jobs


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--games", type=int, default=8, help="games per pairing")
    ap.add_argument("--levels", default=",".join(str(i) for i in range(N_LEVELS)))
    ap.add_argument("--anchors", default="1320,1700,2100,2500", help="Stockfish UCI_Elo values (min 1320)")
    ap.add_argument("--max-diff", type=int, default=3, help="max level gap between level-vs-level pairs")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="experiments/results/elo_games.csv")
    args = ap.parse_args()

    levels = [int(x) for x in args.levels.split(",")]
    anchors = [int(x) for x in args.anchors.split(",")]
    jobs = make_jobs(levels, anchors, args.games, args.max_diff, args.seed)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    print(f"{len(jobs)} games, {args.workers} workers -> {args.out}")
    t0, done = time.time(), 0
    with open(args.out, "w", newline="") as f, mp.Pool(args.workers, initializer=_start_engines) as pool:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        for row in pool.imap_unordered(play_game, jobs):
            w.writerow(row)
            f.flush()
            done += 1
            if done % 5 == 0 or done == len(jobs):
                print(f"  {done}/{len(jobs)} games, {time.time() - t0:.0f}s")
    print("Done.") 