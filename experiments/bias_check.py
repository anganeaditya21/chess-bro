"""Bias check: play 40+ games of a simulated human at level 5 vs a FIXED bot at level 5.
Pass criterion: 95% bootstrap confidence interval of the human's score contains 0.5.

Run from repo root:   python experiments/bias_check.py [--games 40] [--workers 3]
"""
import argparse
import multiprocessing as mp
import os
import random
import sys
import time

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from experiments.simulate import _start_engine, play_game


def bootstrap_ci(scores, n_boot=2000, alpha=0.05):
    scores = np.asarray(scores, dtype=float)
    rng = np.random.default_rng(0)
    boot_means = rng.choice(scores, size=(n_boot, len(scores)), replace=True).mean(axis=1)
    lo = float(np.percentile(boot_means, 100 * (alpha / 2)))
    hi = float(np.percentile(boot_means, 100 * (1 - alpha / 2)))
    return float(scores.mean()), lo, hi


def make_jobs(n_games, seed=42):
    rng = random.Random(seed)
    jobs = []
    for gid in range(n_games):
        s = rng.randrange(10**9)
        job = ("main", "fixed", "L5_off0", ("static", 5), 5, gid, s)
        jobs.append(job)
    return jobs


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--games", type=int, default=40)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    jobs = make_jobs(args.games, args.seed)
    print(f"Running bias check: {len(jobs)} games (Human L5 vs Fixed Bot L5), {args.workers} workers...")
    t0 = time.time()

    scores = []
    with mp.Pool(args.workers, initializer=_start_engine) as pool:
        for i, rows in enumerate(pool.imap_unordered(play_game, jobs), 1):
            sc = rows[0]["score"]
            scores.append(sc)
            if i % 10 == 0 or i == len(jobs):
                print(f"  {i}/{len(jobs)} games, current mean = {np.mean(scores):.3f} ({time.time() - t0:.0f}s)")

    mean_score, lo, hi = bootstrap_ci(scores)
    passed = (lo <= 0.5 <= hi)

    print("\n" + "=" * 50)
    print("BIAS CHECK RESULTS")
    print("=" * 50)
    print(f"Games played: {len(scores)}")
    print(f"Human score:  {mean_score:.3f} [95% CI: {lo:.3f}, {hi:.3f}]")
    print(f"Pass check (interval contains 0.5): {passed}")
    print("=" * 50)

    if not passed:
        print("FAIL: The 95% bootstrap interval does not contain 0.5!")
        sys.exit(1)
    else:
        print("PASS: Search bias is eliminated. The 95% bootstrap interval contains 0.5.")


if __name__ == "__main__":
    main()

