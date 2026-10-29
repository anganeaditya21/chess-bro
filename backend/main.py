import asyncio
import sys
import threading
from contextlib import asynccontextmanager

import chess
import chess.engine
from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from config import STOCKFISH_PATH

# Windows requires ProactorEventLoop for subprocess support in asyncio
if sys.platform == "win32":
    asyncio.set_event_loop_policy(asyncio.WindowsProactorEventLoopPolicy())
from engine.analysis import analyse_move, position_eval
from engine.humanlike import choose_move
from fuzzy.controller import LevelController
from modeling.bayes_net import N_LEVELS, BayesNetEstimator, load_tables, make_prior
from modeling.elo import level_to_elo

TABLES = load_tables()    # probability tables measured from simulated games

play_engine = None        # full-strength engine; the human-like chooser weakens it per level
analysis_engine = None    # full-strength judge (measures Riya's moves)
play_lock = threading.Lock()
analysis_lock = threading.Lock()


@asynccontextmanager
async def lifespan(app):
    global play_engine, analysis_engine
    play_engine = chess.engine.SimpleEngine.popen_uci(STOCKFISH_PATH)
    play_engine.configure({"Hash": 16, "Threads": 1})
    analysis_engine = chess.engine.SimpleEngine.popen_uci(STOCKFISH_PATH)
    analysis_engine.configure({"Hash": 16, "Threads": 1})
    yield
    play_engine.quit()
    analysis_engine.quit()


app = FastAPI(lifespan=lifespan)


class NewGameRequest(BaseModel):
    player_color: str = "white"
    level: int = 3                     # the level the player chose (0-9)


class HistoryItem(BaseModel):
    win_loss: float
    win_best: float
    ply: int


class MoveRequest(BaseModel):
    fen: str
    move: str                          # like "e2e4"
    history: list[HistoryItem] = []    # earlier moves of this game: what the estimator needs
    prior_level: int = 3               # the level the player chose before the game (0-9)
    bot_level: float | None = None     # the bot's current level (None = start at the chosen level)
    since_update: int = 0              # player moves since the controller last acted


def build_state(board, last_move=None, analysis=None, estimate=None, bot=None):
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
        "bot": bot,                # the bot's level, controller counter and last decision
    }


def bot_play(board, level):
    with play_lock:
        return choose_move(play_engine, board, level)


@app.post("/api/new")
def new_game(req: NewGameRequest):
    board = chess.Board()
    last = None
    level = min(N_LEVELS - 1, max(0, req.level))
    if req.player_color == "black":      # bot is white, so it moves first
        m = bot_play(board, level)
        board.push(m)
        last = [chess.square_name(m.from_square), chess.square_name(m.to_square)]
    return build_state(board, last, bot={"level": float(level), "since_update": 0, "decision": None,
                                         "elo": level_to_elo(level)})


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
    estimate["elo"] = level_to_elo(estimate["mean"])          # None until calibrated
    estimate["elo_lo"] = level_to_elo(estimate["lo"])
    estimate["elo_hi"] = level_to_elo(estimate["hi"])

    # the fuzzy controller decides whether the bot's level changes
    ctrl = LevelController(chosen=level, bot_level=req.bot_level, since_update=req.since_update)
    decision = ctrl.after_player_move(estimate["mean"], estimate["sd"], estimate["moves_used"],
                                      analysis["win_played"])
    bot = {"level": round(ctrl.bot_level, 2), "since_update": ctrl.since_update, "decision": decision,
           "elo": level_to_elo(ctrl.bot_level)}

    board.push(move)
    last = [chess.square_name(move.from_square), chess.square_name(move.to_square)]

    if not board.is_game_over():
        bm = bot_play(board, ctrl.bot_level)
        board.push(bm)
        last = [chess.square_name(bm.from_square), chess.square_name(bm.to_square)]

    return build_state(board, last, analysis, estimate, bot)


app.mount("/", StaticFiles(directory="frontend", html=True), name="frontend")