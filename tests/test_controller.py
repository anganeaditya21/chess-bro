import pytest

from fuzzy.baseline import FixedController
from fuzzy.controller import LevelController


def test_every_step_within_max_step():
    ctrl = LevelController(chosen=5.0, bot_level=5.0, band=2.0, max_step=0.5, every=1, min_moves=1)
    # Huge gap that would otherwise produce a big jump
    decision = ctrl.after_player_move(est_mean=9.0, est_sd=0.5, moves_used=5, win_chance=95.0)
    assert decision is not None
    assert abs(decision["step"]) <= 0.5 + 1e-6
    assert abs(decision["new"] - decision["old"]) <= 0.5 + 1e-6


def test_bot_level_stays_inside_band():
    chosen = 4.0
    band = 1.5
    ctrl = LevelController(chosen=chosen, bot_level=5.4, band=band, max_step=0.5, every=1, min_moves=1)
    # Try to push above upper band (chosen + band = 5.5)
    decision = ctrl.after_player_move(est_mean=9.0, est_sd=0.5, moves_used=10, win_chance=95.0)
    assert decision is not None
    assert ctrl.bot_level <= chosen + band + 1e-6

    # Try to push below lower band
    ctrl_low = LevelController(chosen=chosen, bot_level=2.6, band=band, max_step=0.5, every=1, min_moves=1)
    decision_low = ctrl_low.after_player_move(est_mean=0.0, est_sd=0.5, moves_used=10, win_chance=5.0)
    assert decision_low is not None
    assert ctrl_low.bot_level >= chosen - band - 1e-6


def test_controller_acts_only_every_n_and_after_min_moves():
    ctrl = LevelController(chosen=3.0, every=3, min_moves=4)

    # Moves 1 to 3: moves_used < min_moves (4), should not act
    for m in range(1, 4):
        d = ctrl.after_player_move(est_mean=6.0, est_sd=0.5, moves_used=m, win_chance=80.0)
        assert d is None, f"Should not act when moves_used ({m}) < min_moves (4)"

    # Move 4: moves_used == 4, since_update == 4 >= every (3), should act
    d4 = ctrl.after_player_move(est_mean=6.0, est_sd=0.5, moves_used=4, win_chance=80.0)
    assert d4 is not None, "Should act when moves_used >= 4 and since_update >= 3"

    # Move 5 and 6: since_update is 1 and 2, should not act
    d5 = ctrl.after_player_move(est_mean=6.0, est_sd=0.5, moves_used=5, win_chance=80.0)
    assert d5 is None
    d6 = ctrl.after_player_move(est_mean=6.0, est_sd=0.5, moves_used=6, win_chance=80.0)
    assert d6 is None

    # Move 7: since_update is 3 == every, should act
    d7 = ctrl.after_player_move(est_mean=6.0, est_sd=0.5, moves_used=7, win_chance=80.0)
    assert d7 is not None


def test_fixed_controller_never_changes_level():
    ctrl = FixedController(chosen=4.0, bot_level=4.0)
    for m in range(1, 10):
        decision = ctrl.after_player_move(est_mean=8.0, est_sd=0.2, moves_used=m, win_chance=95.0)
        assert decision is None
        assert ctrl.bot_level == 4.0


def test_higher_uncertainty_gives_smaller_change():
    ctrl_sure = LevelController(chosen=4.0, bot_level=4.0, every=1, min_moves=1)
    ctrl_unsure = LevelController(chosen=4.0, bot_level=4.0, every=1, min_moves=1)

    raw_sure, _ = ctrl_sure._raw_step(gap=2.0, win_chance=70.0, est_sd=0.5)
    raw_unsure, _ = ctrl_unsure._raw_step(gap=2.0, win_chance=70.0, est_sd=2.0)

    assert abs(raw_unsure) < abs(raw_sure), (
        f"Higher uncertainty should shrink the change: sure={raw_sure}, unsure={raw_unsure}"
    )
