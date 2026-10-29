"""Baseline controllers to compare the fuzzy controller against. Same guards, no fuzzy logic."""
from fuzzy.controller import LevelController


class FixedController(LevelController):
    """No adaptation at all: the bot stays at the level the player chose."""

    def after_player_move(self, est_mean, est_sd, moves_used, win_chance):
        return None


class ThresholdController(LevelController):
    """Plain if/else rules on the same inputs (gap and winning chance), with hard cut-offs."""

    def _raw_step(self, gap, win_chance, est_sd):
        if gap > 1.0 and win_chance >= 40:
            return 0.5, [("if/else: player more than 1 level above the bot -> up", 1.0)]
        if gap < -1.0 and win_chance <= 60:
            return -0.5, [("if/else: player more than 1 level below the bot -> down", 1.0)]
        if win_chance < 25:
            return -0.25, [("if/else: player is losing badly -> a bit down", 1.0)]
        if win_chance > 75:
            return 0.25, [("if/else: player is winning easily -> a bit up", 1.0)]
        return 0.0, [("if/else: nothing to change", 1.0)]
