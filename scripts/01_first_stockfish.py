import chess
import chess.engine

import sys, os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import STOCKFISH_PATH
board = chess.Board()  # starting position

with chess.engine.SimpleEngine.popen_uci(STOCKFISH_PATH) as engine:
    info = engine.analyse(board, chess.engine.Limit(time=0.1))
    best_move = info["pv"][0]
    score = info["score"].white()

    print("Position (FEN):", board.fen())
    print("Best move:", board.san(best_move))
    print("Evaluation (white's view):", score)