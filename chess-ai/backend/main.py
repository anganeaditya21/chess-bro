import threading
from contextlib import asynccontextmanager

import chess
import chess.engine
from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from config import STOCKFISH_PATH
from engine.analysis import analyse_move, position_eval
from modeling.bayes_net import N_LEVELS, BayesNetEstimator, load_tables, make_prior

TABLES = load_tables()    # probability tables measured from simulated games

play_engine = None        # the weakened bot (what Riya plays against)
analysis_engine = None    # full-strength judge (measures Riya's moves)
play_lock = threading.Lock()
analysis_lock = threading.Lock()


@asynccontextmanager
async def lifespan(app):
    global play_engine, analysis_engine
    play_engine = chess.engine.SimpleEngine.popen_uci(STOCKFISH_PATH)
    play_engine.configure({"Skill Level": 5, "Hash": 16, "Threads": 1})
    analysis_engine = chess.engine.SimpleEngine.popen_uci(STOCKFISH_PATH)
    analysis_engine.configure({"Hash": 16, "Threads": 1})
    yield
    play_engine.quit()
    analysis_engine.quit()


app = FastAPI(lifespan=lifespan)


class NewGameRequest(BaseModel):
    player_color: str = "white"


class HistoryItem(BaseModel):
    win_loss: float
    win_best: float
    ply: int


class MoveRequest(BaseModel):
    fen: str
    move: str                          # like "e2e4"
    history: list[HistoryItem] = []    # earlier moves of this game: what the estimator needs
    prior_level: int = 3               # the level the player chose before the game (0-9)


def build_state(board, last_move=None, analysis=None, estimate=None):
    dests = {}
    for m in board.legal_moves:
        dests.setdefault(chess.square_name(m.from_square), []).append(
            chess.square_name(m.to_square)
        )
    over = board.is_game_over()
    with analysis_lock:
        ev = position_eval(analysis_engine, board)
    return {
        "fen": board.fen(),
        "turn": "white" if board.turn == chess.WHITE else "black",
        "dests": dests,
        "check": board.is_check(),
        "game_over": over,
        "result": board.result() if over else None,
        "last_move": last_move,
        "analysis": analysis,      # judgement of the player's move (or None)
        "eval": ev,                # eval of the position, white's point of view
        "estimate": estimate,      # live level belief (or None)
    }


def bot_play(board):
    with play_lock:
        result = play_engine.play(board, chess.engine.Limit(time=0.1))
    return result.move


@app.post("/api/new")
def new_game(req: NewGameRequest):
    board = chess.Board()
    last = None
    if req.player_color == "black":      # bot is white, so it moves first
        m = bot_play(board)
        board.push(m)
        last = [chess.square_name(m.from_square), chess.square_name(m.to_square)]
    return build_state(board, last)


@app.post("/api/move")
def make_move(req: MoveRequest):
    try:
        board = chess.Board(req.fen)
    except ValueError:
        raise HTTPException(400, "Bad FEN")

    try:
        move = chess.Move.from_uci(req.move)
    except ValueError:
        raise HTTPException(400, "Bad move format")

    # auto-queen
    piece = board.piece_at(move.from_square)
    if piece and piece.piece_type == chess.PAWN and chess.square_rank(move.to_square) in (0, 7):
        move = chess.Move(move.from_square, move.to_square, promotion=chess.QUEEN)

    if move not in board.legal_moves:
        raise HTTPException(400, "Illegal move")

    # judge the player's move BEFORE playing it
    with analysis_lock:
        analysis = analyse_move(analysis_engine, board, move)

    # rebuild the level belief from the whole game so far (the server stays stateless)
    level = min(N_LEVELS - 1, max(0, req.prior_level))
    est = BayesNetEstimator(TABLES, prior=make_prior(level))
    for h in req.history:
        est.update(h.win_loss, h.win_best, h.ply)
    est.update(analysis["win_loss"], analysis["win_best"], analysis["ply"])
    estimate = est.summary()

    board.push(move)
    last = [chess.square_name(move.from_square), chess.square_name(move.to_square)]

    if not board.is_game_over():
        bm = bot_play(board)
        board.push(bm)
        last = [chess.square_name(bm.from_square), chess.square_name(bm.to_square)]

    return build_state(board, last, analysis, estimate)


app.mount("/", StaticFiles(directory="frontend", html=True), name="frontend")