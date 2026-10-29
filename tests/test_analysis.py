import chess
import chess.engine
import pytest

from config import STOCKFISH_PATH
from engine.analysis import analyse_move, position_eval


@pytest.fixture(scope="module")
def engine():
    eng = chess.engine.SimpleEngine.popen_uci(STOCKFISH_PATH)
    yield eng
    eng.quit()


def test_e4_has_small_cpl(engine):
    board = chess.Board()
    analysis = analyse_move(engine, board, chess.Move.from_uci("e2e4"))
    assert analysis["cpl"] <= 50, f"Expected small CPL for 1.e4, got {analysis['cpl']}"
    assert analysis["label"] in ("best", "good")


def test_scholars_mate_nf6_is_blunder(engine):
    # Scholar's mate sequence: 1. e4 e5 2. Qh5 Nc6 3. Bc4
    board = chess.Board()
    for move_uci in ["e2e4", "e7e5", "d1h5", "b8c6", "f1c4"]:
        board.push(chess.Move.from_uci(move_uci))

    # Black plays Nf6?? allowing Qxf7#
    blunder_move = chess.Move.from_uci("g8f6")
    analysis = analyse_move(engine, board, blunder_move)
    assert analysis["cpl"] >= 500, f"Expected large CPL for ...Nf6 blunder, got {analysis['cpl']}"
    assert analysis["label"] == "blunder"


def test_position_eval_after_checkmate(engine):
    # Scholar's mate: 1.e4 e5 2.Qh5 Nc6 3.Bc4 Nf6 4.Qxf7#
    board = chess.Board()
    for move_uci in ["e2e4", "e7e5", "d1h5", "b8c6", "f1c4", "g8f6", "h5f7"]:
        board.push(chess.Move.from_uci(move_uci))

    assert board.is_checkmate()
    ev_white_won = position_eval(engine, board)
    assert ev_white_won["win_white"] == 100.0

    # Fool's mate: 1.f3 e5 2.g4 Qh4# (Black wins)
    board_fools = chess.Board()
    for move_uci in ["f2f3", "e7e5", "g2g4", "d8h4"]:
        board_fools.push(chess.Move.from_uci(move_uci))

    assert board_fools.is_checkmate()
    ev_black_won = position_eval(engine, board_fools)
    assert ev_black_won["win_white"] == 0.0
