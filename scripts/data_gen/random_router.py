"""Random baseline: every turn, pick one of the models uniformly at random (ignores lambda).

Use as a plugin:  multiturnserve arena replay --router scripts/data_gen/random_router.py ...
"""
import numpy as np

from multiturnserve.registry import register_router
from multiturnserve.router import Router


@register_router
class RandomRouter(Router):
    name = "random"
    label = "Random (uniform)"
    encoder_overhead = False   # needs no encoder, so no encoder cost is charged

    def __init__(self, seed: int = 0):
        self.rng = np.random.default_rng(seed)

    def decide(self, turn, state):
        return turn.models[int(self.rng.integers(len(turn.models)))]
