"""Grid Bayesian estimator of a player's rating from their per-move CPL."""
import numpy as np

RATINGS = np.arange(400, 2450, 50)      # 41 candidate ratings: 400, 450, ..., 2400

# ASSUMED model: average CPL falls as rating rises. These numbers are a first
# guess, NOT measured. We calibrate them with simulated players in Phase 5.
A, B, TAU = 12.0, 110.0, 700.0
EST_CPL_CAP = 300.0                     # a 1000-CPL blunder must not dominate the update


def mean_cpl(ratings):
    return A + B * np.exp(-(np.asarray(ratings, dtype=float) - 400.0) / TAU)


def log_likelihood(cpl, ratings=RATINGS):
    """log P(cpl | rating), modelling CPL as exponential with mean mean_cpl(rating)."""
    c = min(float(cpl), EST_CPL_CAP)
    m = mean_cpl(ratings)
    return -np.log(m) - c / m


def make_prior(center, sd=250.0, flat=0.10):
    """Bump around the chosen level + 10% flat, so a wrong choice can be corrected."""
    bump = np.exp(-0.5 * ((RATINGS - center) / sd) ** 2)
    bump /= bump.sum()
    return (1 - flat) * bump + flat / len(RATINGS)


class GridEstimator:
    def __init__(self, prior_center=1000, prior_sd=250.0, flat=0.10,
                 temper=1.0, forget=0.02, skip_plies=6):
        self.prior = make_prior(prior_center, prior_sd, flat)
        self.post = self.prior.copy()
        self.temper = temper            # <1 = more cautious (moves are not truly independent)
        self.forget = forget            # pull toward prior each move, so skill can change
        self.skip_plies = skip_plies    # opening moves say little about skill
        self.n_used = 0

    def update(self, cpl, ply=None):
        if ply is not None and ply <= self.skip_plies:
            return
        p = (1 - self.forget) * self.post + self.forget * self.prior
        logp = np.log(p) + self.temper * log_likelihood(cpl)
        logp -= logp.max()
        p = np.exp(logp)
        self.post = p / p.sum()
        self.n_used += 1

    def summary(self):
        mean = float(np.sum(RATINGS * self.post))
        sd = float(np.sqrt(np.sum(self.post * (RATINGS - mean) ** 2)))
        cdf = np.cumsum(self.post)
        lo = float(RATINGS[np.searchsorted(cdf, 0.10)])
        hi = float(RATINGS[min(np.searchsorted(cdf, 0.90), len(RATINGS) - 1)])
        return {"mean": round(mean), "sd": round(sd), "lo": int(lo), "hi": int(hi),
                "map": int(RATINGS[int(np.argmax(self.post))]), "moves_used": self.n_used}