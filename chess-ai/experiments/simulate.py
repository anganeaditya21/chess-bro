"""Closed-loop simulation: a simulated human (a bot of known level) plays the adaptive bot.

For every game we log, after each human move: the human's true level, the estimator's belief,
and the bot's level. Four bot controllers are compared on identical openings:
  fixed           the bot stays at the level the player chose (no adaptation)
  ifelse          plain if/else rules, same guards
  fuzzy_centroid  the Mamdani controller, centroid defuzzification
  fuzzy_mom       the Mamdani controller, mean-of-maxima defuzzification

Experiments:
  main    static humans (level 2, 5, 8), each choosing their start level 2 too low / right / 2 too high
  switch  a human who plays at level 2 for 20 moves, then suddenly at level 5 (chosen level 3)

Run from the repo root:   python experiments/simulate.py --experiment all --games 10 --workers 3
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
from engine.humanlike import choose_move, random_opening
from fuzzy.baseline import FixedController, ThresholdController
from fuzzy.controller import LevelController
from modeling.bayes_net import BayesNetEstimator, DECIDED_WEIGHT, load_tables, make_prior

MAX_PLIES = 130
TABLES = load_tables()
METHODS = {
    "fixed": lambda chosen: FixedController(chosen),
    "ifelse": lambda chosen: ThresholdController(chosen),
    "fuzzy_centroid": lambda chosen: LevelController(chosen, method="centroid"),
    "fuzzy_mom": lambda chosen: LevelController(chosen, method="mom"),
    "custom": lambda chosen: LevelController(chosen, method="centroid"),
}
FIELDS = ["exp", "method", "scenario", "game_id", "chosen", "move_idx", "human_level",
          "est_mean", "est_sd", "bot_level", "score", "n_moves"]

_ENG = None


def _start_engine():
    global _ENG
    _ENG = chess.engine.SimpleEngine.popen_uci(STOCKFISH_PATH, timeout=120)
    _ENG.configure({"Hash": 16, "Threads": 1})


def _restart_engine():
    try:
        _ENG.close()
    except Exception:
        pass
    _start_engine()


def human_level_at(scn, move_idx):
    if scn[0] == "static":
        return scn[1]
    _, level_before, level_after, at_move = scn
    return level_before if move_idx < at_move else level_after


def _play(job):
    exp, method, scenario, scn, chosen, game_id, seed = job[:7]
    genes = job[7] if len(job) > 7 else {}
    rng = random.Random(seed)
    if "Clear Hash" in _ENG.options:
        _ENG.configure({"Clear Hash": None})
    human_white = (seed % 2 == 0)

    if method == "custom":
        prior_sd = genes.get("prior_sd", 1.5)
        dec_w = genes.get("decided_weight", DECIDED_WEIGHT)
        est = BayesNetEstimator(TABLES, prior=make_prior(chosen, sd=prior_sd), decided_weight=dec_w)
        ctrl = LevelController(
            chosen,
            band=genes.get("band", 2.0),
            max_step=genes.get("max_step", 0.5),
            every=int(genes.get("every", 3)),
            min_moves=int(genes.get("min_moves", 4)),
            method=genes.get("method", "centroid"),
        )
    else:
        est = BayesNetEstimator(TABLES, prior=make_prior(chosen))
        ctrl = METHODS[method](chosen)

    board = random_opening(_ENG, rng)
    rows, n_human = [], 0
    while not board.is_game_over(claim_draw=True) and board.ply() < MAX_PLIES:
        if (board.turn == chess.WHITE) == human_white:                    # the simulated human moves
            level_h = human_level_at(scn, n_human)
            move = choose_move(_ENG, board, level_h, rng)
            a = analyse_move(_ENG, board, move)
            est.update(a["win_loss"], a["win_best"], a["ply"])
            summ = est.summary()
            ctrl.after_player_move(summ["mean"], summ["sd"], summ["moves_used"], a["win_played"])
            rows.append({"exp": exp, "method": method, "scenario": scenario, "game_id": game_id,
                         "chosen": chosen, "move_idx": n_human, "human_level": level_h,
                         "est_mean": summ["mean"], "est_sd": summ["sd"],
                         "bot_level": round(ctrl.bot_level, 3)})
            n_human += 1
        else:                                                              # the adaptive bot moves
            move = choose_move(_ENG, board, ctrl.bot_level, rng)
        board.push(move)

    if board.is_game_over(claim_draw=True):
        result = board.result(claim_draw=True)
    else:
        cp = position_eval(_ENG, board)["cp"]                              # adjudicate
        result = "1-0" if cp > 300 else "0-1" if cp < -300 else "1/2-1/2"
    white_score = {"1-0": 1.0, "0-1": 0.0, "1/2-1/2": 0.5}[result]
    score = white_score if human_white else 1.0 - white_score              # from the human's side
    for r in rows:
        r["score"], r["n_moves"] = score, n_human
    return rows


def play_game(job):
    for attempt in range(3):
        try:
            return _play(job)
        except Exception as err:
            print(f"  (engine problem: {type(err).__name__}; restarting, attempt {attempt + 1}/3)", flush=True)
            _restart_engine()
    raise RuntimeError(f"game failed 3 times: {job[:3]}")


def make_jobs(which, games, humans, offsets, seed):
    rng = random.Random(seed)
    jobs, gid = [], 0
    if which in ("main", "all"):
        for h in humans:
            for off in offsets:
                chosen = min(9, max(0, h + off))
                for _ in range(games):
                    s = rng.randrange(10**9)                               # same opening/colour for every method
                    for m in METHODS:
                        jobs.append(("main", m, f"human{h}", ("static", h), chosen, gid, s))
                        gid += 1
    if which in ("switch", "all"):
        for _ in range(games):
            s = rng.randrange(10**9)
            for m in METHODS:
                jobs.append(("switch", m, "2to5at20", ("switch", 2, 5, 20), 3, gid, s))
                gid += 1
    rng.shuffle(jobs)
    return jobs


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--experiment", default="all", choices=["main", "switch", "all"])
    ap.add_argument("--games", type=int, default=10, help="games per scenario and method")
    ap.add_argument("--humans", default="2,5,8")
    ap.add_argument("--offsets", default="-2,0,2", help="use the form --offsets=-2,0,2")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="experiments/results/sim_moves.csv")
    args = ap.parse_args()

    humans = [int(x) for x in args.humans.split(",")]
    offsets = [int(x) for x in args.offsets.split(",")]
    jobs = make_jobs(args.experiment, args.games, humans, offsets, args.seed)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    print(f"{len(jobs)} games, {args.workers} workers -> {args.out}")
    t0, done = time.time(), 0
    with open(args.out, "w", newline="") as f, mp.Pool(args.workers, initializer=_start_engine) as pool:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        for rows in pool.imap_unordered(play_game, jobs):
            w.writerows(rows)
            f.flush()
            done += 1
            if done % 10 == 0 or done == len(jobs):
                print(f"  {done}/{len(jobs)} games, {time.time() - t0:.0f}s")
    print("Done.")
