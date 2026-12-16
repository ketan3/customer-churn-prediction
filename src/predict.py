import math
import json
from pathlib import Path
from functools import lru_cache

ROOT = Path(__file__).resolve().parents[1]


@lru_cache
def read_model():
    return json.loads((ROOT / "models/model.json").read_text())


def score(row, model=None):
    model = model or read_model()
    effects = {k: (row[k] - mean) / scale * weight
               for k, (mean, scale, weight) in model["numeric"].items()}
    effects.update({k: weights[row[k]] for k, weights in model["categories"].items()})
    logit = model["intercept"] + sum(effects.values())
    p = .5 * (1 + math.tanh(logit / 2))
    return dict(probability=p, threshold=model["threshold"], review=p >= model["threshold"],
                contributions=effects)
