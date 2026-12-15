"""Joint particles retain correlations; updates never factorize the state."""
from dataclasses import dataclass, field
import math

@dataclass
class Belief:
    particles: list[dict[str, float]]
    weights: list[float] = field(default_factory=list)
    families: frozenset[str] = frozenset()

    def __post_init__(self):
        if not self.particles:
            raise ValueError("At least one joint particle is required")
        self.particles = [dict(p) for p in self.particles]
        if isinstance(self.families, str) or any(not isinstance(f, str) or not f for f in self.families):
            raise ValueError("Families must be nonempty identifiers")
        self.families = frozenset(self.families)
        keys = set(self.particles[0])
        if any(set(p) != keys or any(not math.isfinite(v) for v in p.values()) for p in self.particles):
            raise ValueError("Particles must share finite-valued variables")
        if not self.weights:
            self.weights = [1.0] * len(self.particles)
        if len(self.weights) != len(self.particles) or any(w < 0 or not math.isfinite(w) for w in self.weights):
            raise ValueError("Invalid weights")
        scale = max(self.weights)
        if scale <= 0:
            raise ValueError("Zero posterior support")
        scaled = [w / scale for w in self.weights]
        total = math.fsum(scaled)
        self.weights = [w / total for w in scaled]

    @property
    def ess(self):
        return 1 / sum(w*w for w in self.weights)

    def update(self, action, observation):
        if action.family in self.families:
            return self
        logs = [math.log(w) + action.model.log_likelihood(observation, p[action.variable])
                if w else -math.inf for p, w in zip(self.particles, self.weights)]
        peak = max(logs)
        if not math.isfinite(peak):
            raise ValueError("Observation has no posterior support")
        return Belief(self.particles, [math.exp(v-peak) for v in logs], self.families | {action.family})
