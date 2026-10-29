import pytest
from fastapi.testclient import TestClient

from backend.main import app


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        yield c


def test_new_game_as_white_and_black(client):
    # As White: bot has not moved, turn is white
    r_white = client.post("/api/new", json={"player_color": "white", "level": 3})
    assert r_white.status_code == 200
    data_white = r_white.json()
    assert data_white["turn"] == "white"
    assert data_white["game_over"] is False
    assert data_white["last_move"] is None
    assert data_white["bot"]["level"] == 3.0
    assert data_white["bot"]["elo"] is not None

    # As Black: bot is White and moves first, turn is black
    r_black = client.post("/api/new", json={"player_color": "black", "level": 4})
    assert r_black.status_code == 200
    data_black = r_black.json()
    assert data_black["turn"] == "black"
    assert data_black["last_move"] is not None
    assert len(data_black["last_move"]) == 2
    assert data_black["bot"]["level"] == 4.0
    assert data_black["bot"]["elo"] is not None


def test_legal_move(client):
    # Start game as White
    r_new = client.post("/api/new", json={"player_color": "white", "level": 3})
    state_new = r_new.json()

    # Play 1. e2e4
    r_move = client.post(
        "/api/move",
        json={
            "fen": state_new["fen"],
            "move": "e2e4",
            "history": [],
            "prior_level": 3,
            "bot_level": 3.0,
            "since_update": 0,
        },
    )
    assert r_move.status_code == 200
    state_move = r_move.json()
    assert state_move["analysis"] is not None
    assert state_move["analysis"]["move"] == "e2e4"
    assert state_move["estimate"] is not None
    assert state_move["estimate"]["elo"] is not None
    assert state_move["bot"]["level"] is not None


def test_illegal_move_returns_400(client):
    r_new = client.post("/api/new", json={"player_color": "white", "level": 3})
    state = r_new.json()

    # Try illegal pawn move e2e5 on move 1
    r_bad = client.post(
        "/api/move",
        json={
            "fen": state["fen"],
            "move": "e2e5",
            "history": [],
            "prior_level": 3,
            "bot_level": 3.0,
            "since_update": 0,
        },
    )
    assert r_bad.status_code == 400
    assert "Illegal move" in r_bad.text


def test_out_of_range_levels_clamped(client):
    # Level below 0 clamped to 0
    r_low = client.post("/api/new", json={"player_color": "white", "level": -5})
    assert r_low.status_code == 200
    assert r_low.json()["bot"]["level"] == 0.0

    # Level above 9 clamped to 9
    r_high = client.post("/api/new", json={"player_color": "white", "level": 25})
    assert r_high.status_code == 200
    assert r_high.json()["bot"]["level"] == 9.0
