"""Test live HTTP server running on localhost:8000."""
import urllib.request
import json
import time

def test_live_server():
    base_url = "http://127.0.0.1:8000"

    def post_json(endpoint, data):
        req = urllib.request.Request(
            f"{base_url}{endpoint}",
            data=json.dumps(data).encode("utf-8"),
            headers={"Content-Type": "application/json"}
        )
        with urllib.request.urlopen(req) as resp:
            return json.loads(resp.read().decode("utf-8"))

    print("Testing live server at", base_url)

    # 1. White player
    state = post_json("/api/new", {"player_color": "white", "level": 3})
    print("New game (white) OK. FEN:", state["fen"])
    assert state["bot"]["elo"] is not None, "bot.elo is None in /api/new"

    history = []
    moves = ["e2e4", "g1f3", "d2d4"]
    for m in moves:
        res = post_json("/api/move", {
            "fen": state["fen"],
            "move": m,
            "history": history,
            "prior_level": 3,
            "bot_level": state["bot"]["level"],
            "since_update": state["bot"]["since_update"]
        })
        state = res
        a = state["analysis"]
        est = state["estimate"]
        bot = state["bot"]
        print(f"Move {m} -> last_move: {state.get('last_move')}, bot_level: {bot['level']}, bot_elo: {bot['elo']}, est_elo: {est['elo']}")
        assert est["elo"] is not None, "estimate.elo is None"
        assert bot["elo"] is not None, "bot.elo is None"
        history.append({"win_loss": a["win_loss"], "win_best": a["win_best"], "ply": a["ply"]})

    # 2. Black player
    state_b = post_json("/api/new", {"player_color": "black", "level": 3})
    print("New game (black) OK. Bot opened with:", state_b["last_move"])
    assert state_b["bot"]["elo"] is not None, "bot.elo is None for black"

    history_b = []
    moves_b = ["e7e5", "b8c6", "g8f6"]
    for m in moves_b:
        res_b = post_json("/api/move", {
            "fen": state_b["fen"],
            "move": m,
            "history": history_b,
            "prior_level": 3,
            "bot_level": state_b["bot"]["level"],
            "since_update": state_b["bot"]["since_update"]
        })
        state_b = res_b
        a = state_b["analysis"]
        est = state_b["estimate"]
        bot = state_b["bot"]
        print(f"Black Move {m} -> last_move: {state_b.get('last_move')}, bot_level: {bot['level']}, bot_elo: {bot['elo']}, est_elo: {est['elo']}")
        assert est["elo"] is not None, "estimate.elo is None for black"
        assert bot["elo"] is not None, "bot.elo is None for black"
        history_b.append({"win_loss": a["win_loss"], "win_best": a["win_best"], "ply": a["ply"]})

    print("\nALL LIVE HTTP SMOKE TESTS PASSED!")

if __name__ == "__main__":
    test_live_server()

