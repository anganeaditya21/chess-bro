import threading
from contextlib import asynccontextmanager

import chess
import chess.engine
from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from config import STOCKFISH_PATH

engine = None
engine_lock = threading.Lock()   # Stockfish handles one request at a time


@asynccontextmanager
async def lifespan(app):
    """Start Stockfish when the server starts, stop it when the server stops."""
    global engine
    engine = chess.engine.SimpleEngine.popen_uci(STOCKFISH_PATH)
    engine.configure({"Skill Level": 5})   # fixed strength for now (0-20)
    yield
    engine.quit()


app = FastAPI(lifespan=lifespan)


class NewGameRequest(BaseModel):
    player_color: str = "white"


class MoveRequest(BaseModel):
    fen: str
    move: str        # like "e2e4"


def build_state(board, last_move=None):
    """Everything the browser needs to draw the board."""
    dests = {}
    for m in board.legal_moves:
        dests.setdefault(chess.square_name(m.from_square), []).append(
            chess.square_name(m.to_square)
        )
    over = board.is_game_over()
    return {
        "fen": board.fen(),
        "turn": "white" if board.turn == chess.WHITE else "black",
        "dests": dests,
        "check": board.is_check(),
        "game_over": over,
        "result": board.result() if over else None,
        "last_move": last_move,
    }


def bot_play(board):
    with engine_lock:
        result = engine.play(board, chess.engine.Limit(time=0.1))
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

    # auto-queen: if a pawn reaches the last rank, promote to queen
    piece = board.piece_at(move.from_square)
    if piece and piece.piece_type == chess.PAWN and chess.square_rank(move.to_square) in (0, 7):
        move = chess.Move(move.from_square, move.to_square, promotion=chess.QUEEN)

    if move not in board.legal_moves:
        raise HTTPException(400, "Illegal move")

    board.push(move)
    last = [chess.square_name(move.from_square), chess.square_name(move.to_square)]

    if not board.is_game_over():
        bm = bot_play(board)
        board.push(bm)
        last = [chess.square_name(bm.from_square), chess.square_name(bm.to_square)]

    return build_state(board, last)


# Must come LAST: serves the web page from the frontend/ folder
app.mount("/", StaticFiles(directory="frontend", html=True), name="frontend")