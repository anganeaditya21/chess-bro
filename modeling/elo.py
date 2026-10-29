"""Map bot levels (0-9) to an approximate Elo, using modeling/elo_map.json from calibration."""
import json
import os

import numpy as np

ELO_MAP_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "elo_map.json")

try:
    with open(ELO_MAP_PATH) as f:
        _MAP = json.load(f)
except FileNotFoundError:
    _MAP = None            # not calibrated yet: the site simply shows no Elo


def level_to_elo(level):
    """Approximate Elo of a (possibly fractional) level, or None if not calibrated."""
    if _MAP is None:
        return None
    return int(round(float(np.interp(level, _MAP["level_points"], _MAP["elo"]))))