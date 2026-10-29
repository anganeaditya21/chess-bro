import numpy as np
import pytest

from modeling.bayes_net import (
    BayesNetEstimator,
    load_tables,
    make_prior,
    SKIP_PLIES,
    TABLES_PATH,
)


def test_tables_load_and_sum_to_one():
    tables = load_tables(TABLES_PATH)
    assert tables.shape == (10, 3, 6), f"Expected shape (10, 3, 6), got {tables.shape}"
    row_sums = tables.sum(axis=2)
    assert np.allclose(row_sums, 1.0), "Each probability distribution over quality bins must sum to 1.0"


def test_first_six_plies_ignored():
    tables = load_tables()
    prior = make_prior(center=3)
    est = BayesNetEstimator(tables, prior=prior)
    initial_summary = est.summary()

    # Feed updates for plies 1 through 6
    for ply in range(1, SKIP_PLIES + 1):
        est.update(win_loss=50.0, win_best=50.0, ply=ply)

    assert est.n_used == 0, "Estimator should ignore moves with ply <= SKIP_PLIES"
    after_summary = est.summary()
    assert initial_summary["mean"] == after_summary["mean"]
    assert initial_summary["sd"] == after_summary["sd"]


def test_run_of_near_perfect_moves_raises_level():
    tables = load_tables()
    est = BayesNetEstimator(tables, prior=make_prior(center=2))
    start_mean = est.summary()["mean"]

    # Play 10 near-perfect moves in balanced positions (ply >= 7)
    for ply in range(7, 17):
        est.update(win_loss=0.0, win_best=50.0, ply=ply)

    end_mean = est.summary()["mean"]
    assert end_mean > start_mean, f"Expected mean level to rise, but was {start_mean} -> {end_mean}"


def test_run_of_blunders_lowers_level():
    tables = load_tables()
    est = BayesNetEstimator(tables, prior=make_prior(center=7))
    start_mean = est.summary()["mean"]

    # Play 10 major blunders in balanced positions (ply >= 7)
    for ply in range(7, 17):
        est.update(win_loss=45.0, win_best=50.0, ply=ply)

    end_mean = est.summary()["mean"]
    assert end_mean < start_mean, f"Expected mean level to fall, but was {start_mean} -> {end_mean}"
