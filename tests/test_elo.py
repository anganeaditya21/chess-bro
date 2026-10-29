import pytest

from modeling.elo import level_to_elo


def test_level_to_elo_is_non_decreasing():
    elos = [level_to_elo(l) for l in range(10)]
    assert all(elo is not None for elo in elos), "All calibrated levels should have non-null Elo ratings"
    for i in range(len(elos) - 1):
        assert elos[i] <= elos[i + 1], (
            f"Elo should be non-decreasing with level, but level {i} ({elos[i]}) > level {i+1} ({elos[i+1]})"
        )


def test_fractional_levels_are_monotonic():
    fractional_levels = [x * 0.5 for x in range(19)]  # 0.0, 0.5, 1.0, ..., 9.0
    elos = [level_to_elo(l) for l in fractional_levels]
    for i in range(len(elos) - 1):
        assert elos[i] <= elos[i + 1]
