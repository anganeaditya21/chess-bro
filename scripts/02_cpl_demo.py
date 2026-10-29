import chess
import chess.engine


import sys, os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import STOCKFISH_PATH

LIMIT = chess.engine.Limit(time=0.2)

def eval_cp(info, player):
    """Evaluation in centipawns from `player`'s point of view."""
    return info["score"].pov(player).score(mate_score=10000)

def cpl_of_move(engine, board, move):
    player = board.turn
    best_info = engine.analyse(board, LIMIT)
    best_eval = eval_cp(best_info, player)

    board_after = board.copy()
    board_after.push(move)
    after_info = engine.analyse(board_after, LIMIT)
    played_eval = eval_cp(after_info, player)

    return max(0, best_eval - played_eval)

with chess.engine.SimpleEngine.popen_uci(STOCKFISH_PATH) as engine:
    board = chess.Board()
    for san in ["e4", "Nf3", "f3", "g4"]:
        move = board.parse_san(san)
        print(f"{san:5} -> CPL = {cpl_of_move(engine, board, move)}")