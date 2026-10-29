"""Fuzzy controller that decides how the bot's level should change during a game.

Inputs : gap   = estimated player level - current bot level      (levels)
         score = player's winning chance after their move         (0-100 %)
         sd    = uncertainty of the estimate                      (levels)
Output : delta = change of the bot's level                        (-1 .. +1)

Guards (so the bot never feels erratic or exploitable):
  band      : the bot stays within +-band levels of the level the player CHOSE
  max_step  : the level never changes by more than this in one update
  every     : the controller only acts every n-th player move
  min_moves : ...and only after the estimator has counted this many moves
"""
import numpy as np

from fuzzy.mamdani import Mamdani, trapmf, trimf

N_LEVELS = 10
UNIVERSE = np.linspace(-1.0, 1.0, 201)

INPUTS = {
    "gap": {
        "weaker":   lambda x: trapmf(x, -6, -6, -2.0, -0.5),     # player weaker than the bot
        "matched":  lambda x: trimf(x, -1.5, 0.0, 1.5),
        "stronger": lambda x: trapmf(x, 0.5, 2.0, 6, 6),         # player stronger than the bot
    },
    "score": {
        "losing":   lambda x: trapmf(x, 0, 0, 25, 45),
        "even":     lambda x: trimf(x, 30, 50, 70),
        "winning":  lambda x: trapmf(x, 55, 75, 100, 100),
    },
    "sd": {
        "unsure":   lambda x: trapmf(x, 1.15, 1.40, 3, 3),       # 1.40+ = very unsure, 1.15- = not unsure
    },
}

OUT_SETS = {
    "down_big":   trimf(UNIVERSE, -1.0, -1.0, -0.5),
    "down_small": trimf(UNIVERSE, -1.0, -0.5, 0.0),
    "hold":       trimf(UNIVERSE, -0.5, 0.0, 0.5),
    "up_small":   trimf(UNIVERSE, 0.0, 0.5, 1.0),
    "up_big":     trimf(UNIVERSE, 0.5, 1.0, 1.0),
}

RULES = [
    ("player weaker than bot AND losing -> make the bot much weaker", [("gap", "weaker"), ("score", "losing")], "down_big"),
    ("player weaker than bot AND game even -> make the bot a bit weaker", [("gap", "weaker"), ("score", "even")], "down_small"),
    ("player weaker than bot BUT winning -> keep the bot", [("gap", "weaker"), ("score", "winning")], "hold"),
    ("player matches bot AND losing -> make the bot a bit weaker", [("gap", "matched"), ("score", "losing")], "down_small"),
    ("player matches bot AND game even -> keep the bot", [("gap", "matched"), ("score", "even")], "hold"),
    ("player matches bot AND winning -> make the bot a bit stronger", [("gap", "matched"), ("score", "winning")], "up_small"),
    ("player stronger than bot BUT losing -> keep the bot", [("gap", "stronger"), ("score", "losing")], "hold"),
    ("player stronger than bot AND game even -> make the bot a bit stronger", [("gap", "stronger"), ("score", "even")], "up_small"),
    ("player stronger than bot AND winning -> make the bot much stronger", [("gap", "stronger"), ("score", "winning")], "up_big"),
    ("estimate is unsure -> keep the bot", [("sd", "unsure")], "hold"),
]

FIS = Mamdani(INPUTS, UNIVERSE, OUT_SETS, RULES, method="centroid")


class LevelController:
    """State of one game's controller. The server rebuilds it from the request each move."""

    def __init__(self, chosen, bot_level=None, since_update=0, band=2.0, max_step=0.5,
                 every=3, min_moves=4, method="centroid"):
        self.chosen = float(chosen)
        self.bot_level = self.chosen if bot_level is None else float(bot_level)
        self.since_update = int(since_update)
        self.band, self.max_step, self.every, self.min_moves = band, max_step, every, min_moves
        self.method = method

    def _raw_step(self, gap, win_chance, est_sd):
        """The unguarded change of level, plus the rules that produced it. Baselines override this."""
        return FIS.infer({"gap": gap, "score": win_chance, "sd": est_sd}, method=self.method)

    def after_player_move(self, est_mean, est_sd, moves_used, win_chance):
        """Call after each player move. Returns a decision dict when it acts, else None."""
        self.since_update += 1
        if self.since_update < self.every or moves_used < self.min_moves:
            return None
        self.since_update = 0

        gap = est_mean - self.bot_level
        raw, fired = self._raw_step(gap, win_chance, est_sd)
        step = float(np.clip(raw, -self.max_step, self.max_step))                       # guard: max step
        lo = max(0.0, self.chosen - self.band)
        hi = min(N_LEVELS - 1.0, self.chosen + self.band)
        new_level = float(np.clip(self.bot_level + step, lo, hi))                      # guard: band
        decision = {"old": round(self.bot_level, 2), "new": round(new_level, 2),
                    "gap": round(gap, 2), "score": round(win_chance, 1), "sd": round(est_sd, 2),
                    "raw": round(raw, 3), "step": round(step, 3), "fired": fired[:3]}
        self.bot_level = new_level
        return decision
