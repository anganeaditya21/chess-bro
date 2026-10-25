"""A small, readable Mamdani fuzzy inference engine (no external fuzzy library).

Mamdani steps:  1) fuzzify the inputs      -> membership degree of each fuzzy set
                2) apply the rules         -> rule strength = MIN of its conditions (AND)
                3) clip each rule's output set at its strength
                4) aggregate all clipped sets with MAX
                5) defuzzify               -> one crisp number (centroid or mean of maxima)
"""
import numpy as np


def trapmf(x, a, b, c, d):
    """Trapezoid: rises a->b, flat b->c, falls c->d. a==b or c==d gives a vertical edge."""
    x = np.asarray(x, dtype=float)
    up = np.ones_like(x) if b == a else np.clip((x - a) / (b - a), 0.0, 1.0)
    down = np.ones_like(x) if d == c else np.clip((d - x) / (d - c), 0.0, 1.0)
    return np.minimum(up, down)


def trimf(x, a, b, c):
    """Triangle with its peak at b."""
    return trapmf(x, a, b, b, c)


def gaussmf(x, mean, sigma):
    x = np.asarray(x, dtype=float)
    return np.exp(-0.5 * ((x - mean) / sigma) ** 2)


def defuzzify(universe, mu, method="centroid"):
    if mu.max() <= 1e-12:
        return 0.0                                    # no rule fired: do nothing
    if method == "centroid":                          # centre of area
        return float(np.sum(universe * mu) / np.sum(mu))
    if method == "mom":                               # mean of maxima
        return float(universe[mu >= mu.max() - 1e-9].mean())
    raise ValueError(f"unknown defuzzification method: {method}")


class Mamdani:
    def __init__(self, inputs, universe, out_sets, rules, method="centroid"):
        """inputs:   {var: {set_name: function(x) -> degree}}
        universe: array of output values, e.g. np.linspace(-1, 1, 201)
        out_sets: {set_name: membership array over `universe`}
        rules:    list of (text, [(var, set_name), ...], out_set_name)"""
        self.inputs, self.universe, self.out_sets = inputs, universe, out_sets
        self.rules, self.method = rules, method

    def infer(self, values, method=None):
        degrees = {var: {s: float(f(values[var])) for s, f in sets.items()}
                   for var, sets in self.inputs.items()}                      # 1) fuzzify
        agg = np.zeros_like(self.universe)
        fired = []
        for text, conditions, out in self.rules:
            strength = min(degrees[v][s] for v, s in conditions)              # 2) AND = min
            fired.append((text, round(strength, 3)))
            agg = np.maximum(agg, np.minimum(strength, self.out_sets[out]))   # 3) clip, 4) aggregate
        crisp = defuzzify(self.universe, agg, method or self.method)          # 5) defuzzify
        fired.sort(key=lambda t: -t[1])
        return crisp, fired