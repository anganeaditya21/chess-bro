"""Smoke test for FastAPI server endpoints (/api/new and /api/move)."""
import sys
import os

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from fastapi.testclient import TestClient
from backend.main import app

def run_smoke_test():
    with TestClient(app) as client:
        # 1. White player
        res = client.post("/api/new", json={"player_color": "white", "level": 3})
        assert res.status_code == 200, f"/api/new failed: {res.text}"
        state = res.json()
        print("New game (white) OK.")

        history = []
        moves = ["e2e4", "g1f3", "d2d4"]
        for m in moves:
            res = client.post("/api/move", json={
                "fen": state["fen"],
                "move": m,
                "history": history,
                "prior_level": 3,
                "bot_level": state["bot"]["level"],
                "since_update": state["bot"]["since_update"],
            })
            assert res.status_code == 200, f"Move {m} failed: {res.text}"
            state = res.json()
            assert state["estimate"]["elo"] is not None, "estimate.elo is None"
            assert state["bot"]["elo"] is not None, "bot.elo is None"
            history.append({
                "win_loss": state["analysis"]["win_loss"],
                "win_best": state["analysis"]["win_best"],
                "ply": state["analysis"]["ply"],
            })
            print(f"  Played {m} -> bot responded {state.get('last_move')}, bot level {state['bot']['level']} (Elo {state['bot']['elo']}), est Elo {state['estimate']['elo']}")

        # 2. Black player
        res_b = client.post("/api/new", json={"player_color": "black", "level": 3})
        assert res_b.status_code == 200, f"/api/new black failed: {res_b.text}"
        state_b = res_b.json()
        assert state_b["last_move"] is not None, "Bot did not make first move for black player"
        print("New game (black) OK, bot opened with:", state_b["last_move"])
        print("ALL SMOKE TESTS PASSED!")

if __name__ == "__main__":
    run_smoke_test()
