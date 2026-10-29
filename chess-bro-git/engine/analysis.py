import math
import chess
import chess.engine

MATE_CP = 10000                                   # a forced mate counts as this many centipawns
CPL_CAP = 1000                                    # stops one huge blunder from dominating later math
ANALYSIS_LIMIT = chess.engine.Limit(depth=12)     # fixed depth = same quality on every machine


def win_percent(cp):
    """Centipawns -> chance of winning (0-100). Same curve family Lichess uses."""
    return 50 + 50 * (2 / (1 + math.exp(-0.00368208 * cp)) - 1)


def score_cp(info, color):
    """Stockfish's score in centipawns, from `color`'s point of view."""
    return info["score"].pov(color).score(mate_score=MATE_CP)


def classify(win_loss, is_best):
    if is_best:
        return "best"
    if win_loss < 10:
        return "good"
    if win_loss < 20:
        return "inaccuracy"
    if win_loss < 30:
        return "mistake"
    return "blunder"


def analyse_move(engine, board, move, limit=ANALYSIS_LIMIT):
    """Judge `move` played on `board` (the position BEFORE the move)."""
    mover = board.turn
    san = board.san(move)

    info = engine.analyse(board, limit)
    best_move = info["pv"][0]
    best_eval = score_cp(info, mover)
    best_san = board.san(best_move)

    if move == best_move:
        played_eval = best_eval                    # no need to analyse twice
    else:
        after = board.copy()
        after.push(move)
        if after.is_checkmate():
            played_eval = MATE_CP
        elif after.is_game_over():
            played_eval = 0                        # stalemate / draw
        else:
            played_eval = score_cp(engine.analyse(after, limit), mover)

    cpl = max(0, min(CPL_CAP, best_eval - played_eval))
    win_best = win_percent(best_eval)
    win_played = win_percent(played_eval)
    win_loss = max(0.0, win_best - win_played)

    return {
        "ply": board.ply() + 1,
        "color": "white" if mover == chess.WHITE else "black",
        "fen_before": board.fen(),
        "move": move.uci(),
        "san": san,
        "best_move": best_move.uci(),
        "best_san": best_san,
        "best_eval": best_eval,
        "played_eval": played_eval,
        "cpl": cpl,
        "win_best": round(win_best, 1),
        "win_played": round(win_played, 1),
        "win_loss": round(win_loss, 1),
        "label": classify(win_loss, move == best_move),
    }


def position_eval(engine, board, limit=ANALYSIS_LIMIT):
    """Evaluation of the position from WHITE's point of view (for the eval bar)."""
    if board.is_checkmate():
        cp = -MATE_CP if board.turn == chess.WHITE else MATE_CP
    elif board.is_game_over():
        cp = 0
    else:
        cp = score_cp(engine.analyse(board, limit), chess.WHITE)
    return {"cp": cp, "win_white": round(win_percent(cp), 1)}