"""Posterior predictive action valuation, using no future real observations."""
from dataclasses import dataclass
import math
from .calibration import ResidualModel
from .program import propagate, entropy

@dataclass(frozen=True)
class Action:
    name: str
    variable: str
    family: str
    cost: float
    model: ResidualModel
    audio_seconds: float = 0.0

    def __post_init__(self):
        if not self.name or not self.family or not math.isfinite(self.cost) or self.cost <= 0 or not math.isfinite(self.audio_seconds) or self.audio_seconds < 0:
            raise ValueError("Invalid action metadata")


def utility(action, programs, belief, rng, samples, cost_weight):
    if not isinstance(samples, int) or isinstance(samples, bool) or samples < 1:
        raise ValueError("Predictive sample count must be a positive integer")
    # An indirect measurement can inform the answer through joint correlations.
    # Only absent variables and repeated evidence can be safely excluded here.
    if action.variable not in belief.particles[0] or action.family in belief.families:
        return -math.inf
    future = 0.0
    for _ in range(samples):
        state = rng.choices(belief.particles, weights=belief.weights)[0]
        observation = action.model.sample(state[action.variable], rng)
        posterior = belief.update(action, observation)
        future += entropy(propagate(programs, posterior)) / samples
    return (entropy(propagate(programs, belief))-future)*action.model.reliability - cost_weight*action.cost
