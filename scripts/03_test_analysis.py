import sys, os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import STOCKFISH_PATH

import chess
import chess.engine
from engine.analysis import analyse_move, position_eval


def show(title, r):
    print(f"{title:28} played {r['san']:6} best {r['best_san']:6} "
          f"CPL {r['cpl']:5}  win-loss {r['win_loss']:5}  -> {r['label']}")


with chess.engine.SimpleEngine.popen_uci(STOCKFISH_PATH) as eng:
    # 1. A normal opening move
    b = chess.Board()
    show("1.e4 (good opening)", analyse_move(eng, b, b.parse_san("e4")))
    show("1.f3 (weak opening)", analyse_move(eng, b, b.parse_san("f3")))

    # 2. Scholar's mate: Black must defend f7
    b = chess.Board()
    for san in ["e4", "e5", "Qh5", "Nc6", "Bc4"]:
        b.push_san(san)
    show("...Qe7 (defends)", analyse_move(eng, b, b.parse_san("Qe7")))
    show("...Nf6?? (allows mate)", analyse_move(eng, b, b.parse_san("Nf6")))

    # 3. The mating move itself, and the position after it
    b.push_san("Nf6")
    show("Qxf7# (checkmate)", analyse_move(eng, b, b.parse_san("Qxf7")))
    b.push_san("Qxf7")
    print("Eval after mate:", position_eval(eng, b))