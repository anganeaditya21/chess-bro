import sys, os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from modeling.bayes_grid import GridEstimator, mean_cpl


def fake_player_cpl(rng, rating):
    """Same AVERAGE CPL as the model, but a different SHAPE: rare big blunders + small noise."""
    m = float(mean_cpl(rating))
    p_blunder = 0.05
    blunder_mean = 325.0                                  # uniform(150, 500)
    small_mean = max(1.0, (m - p_blunder * blunder_mean) / (1 - p_blunder))
    if rng.random() < p_blunder:
        return float(rng.uniform(150, 500))
    return float(rng.exponential(small_mean))


def run(true_rating, chosen_level, n_moves=40, seed=0, **kw):
    rng = np.random.default_rng(seed)
    est = GridEstimator(prior_center=chosen_level, skip_plies=0, **kw)
    out = []
    for i in range(n_moves):
        est.update(fake_player_cpl(rng, true_rating))
        out.append(est.summary()["mean"])
    return out


def moves_to_within(path, truth, tol=150):
    for i in range(len(path)):
        if all(abs(x - truth) <= tol for x in path[i:]):
            return i + 1
    return None


print("true  chosen |  est@5  est@10  est@20  est@40 | moves to stay within +-150 (median of 30 seeds)")
for true_r, chosen in [(800, 800), (800, 1200), (1400, 1400), (1400, 900), (1800, 1000), (600, 1500)]:
    paths = [run(true_r, chosen, seed=s) for s in range(30)]
    med = lambda k: int(np.median([p[k] for p in paths]))
    mt = [moves_to_within(p, true_r) for p in paths]
    ok = [m for m in mt if m is not None]
    mt_med = int(np.median(ok)) if len(ok) > 15 else "not reached"
    print(f"{true_r:4}  {chosen:6} | {med(4):6}  {med(9):6}  {med(19):6}  {med(39):6} | {mt_med}")


print("\nPlayer changes midway: 800 for 25 moves, then 1600 for 25 moves (chosen level 800)")
rng_paths = []
for s in range(30):
    rng = np.random.default_rng(100 + s)
    est = GridEstimator(prior_center=800, skip_plies=0)
    path = []
    for i in range(50):
        est.update(fake_player_cpl(rng, 800 if i < 25 else 1600))
        path.append(est.summary()["mean"])
    rng_paths.append(path)
for k in (9, 24, 29, 34, 39, 49):
    print(f"  after move {k + 1:2}: median estimate {int(np.median([p[k] for p in rng_paths]))}")

est = GridEstimator(prior_center=1000, skip_plies=0)
rng = np.random.default_rng(1)
for _ in range(20):
    est.update(fake_player_cpl(rng, 1000))
print("\nExample summary after 20 moves of a true-1000 player:", est.summary())