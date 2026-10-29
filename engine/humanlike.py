"""Human-like weak player: Stockfish proposes its top 5 moves, we pick one by softmax.

Two knobs make a level weaker:
  * search depth  - a shallow search misses tactics, like a human would
  * temperature T - a higher T picks worse candidate moves more often

Levels can be fractional (e.g. 4.5): depth and temperature are interpolated between levels.
"""
import math
import random

import chess
import chess.engine
import numpy as np

from engine.analysis import MATE_CP, position_eval

#          level:   0    1    2    3    4    5    6    7    8    9
DEPTHS = [          1,   2,   2,   3,   3,   4,   5,   6,   8,  10]
TEMPS  = [        300, 220, 160, 120,  90,  70,  50,  35,  22,  12]
N_LEVELS = len(DEPTHS)
N_CANDIDATES = 5


def level_params(level):
    """(search depth, temperature) for a possibly fractional level."""
    level = min(max(float(level), 0.0), N_LEVELS - 1.0)
    xs = np.arange(N_LEVELS)
    depth = int(round(float(np.interp(level, xs, DEPTHS))))
    temp = float(np.interp(level, xs, TEMPS))
    return depth, temp


def choose_move(engine, board, level, rng=random):
    """Pick a move for a player of the given level (0 = weakest, 9 = strongest)."""
    n_legal = board.legal_moves.count()
    if n_legal == 1:
        return next(iter(board.legal_moves))

    depth, temp = level_params(level)
    # game=object() makes python-chess send "ucinewgame", so Stockfish starts this search with an empty
    # memory. Without it, positions searched earlier (by the judge, or by a stronger opponent) would
    # give the bot a free deep look and make every level stronger than its settings say.
    infos = engine.analyse(board, chess.engine.Limit(depth=depth),
                           multipv=min(N_CANDIDATES, n_legal), game=object())
    mover = board.turn
    cands = [(i["pv"][0], i["score"].pov(mover).score(mate_score=MATE_CP)) for i in infos]
    best = max(cp for _, cp in cands)
    weights = [math.exp((cp - best) / temp) for _, cp in cands]
    return rng.choices([m for m, _ in cands], weights=weights, k=1)[0]


def random_opening(engine, rng, plies=6):
    """A few random plies, accepted only if the position is roughly balanced."""
    for _ in range(30):
        b = chess.Board()
        for _ in range(plies):
            b.push(rng.choice(list(b.legal_moves)))
            if b.is_game_over():
                break
        if not b.is_game_over() and abs(position_eval(engine, b)["cp"]) <= 150:
            return b
    return chess.Board()
