"""Offline residual calibration. Residual convention: observed minus truth."""
from dataclasses import dataclass, asdict
import json
import math
from statistics import mean, pstdev
from pathlib import Path

@dataclass(frozen=True)
class ResidualModel:
    bias: float
    sigma: float
    reliability: float = 1.0

    def __post_init__(self):
        if not all(math.isfinite(v) for v in (self.bias, self.sigma, self.reliability)) or self.sigma <= 0 or not 0 <= self.reliability <= 1:
            raise ValueError("Invalid calibration parameters")

    @classmethod
    def fit(cls, observed, truth, tolerance):
        if len(observed) != len(truth) or len(truth) < 2 or not math.isfinite(tolerance) or tolerance <= 0:
            raise ValueError("Need paired calibration data and positive tolerance")
        errors = [o-t for o,t in zip(observed, truth)]
        if any(not math.isfinite(e) for e in errors):
            raise ValueError("Calibration residuals must be finite")
        return cls(mean(errors), max(pstdev(errors), 1e-6), sum(abs(e)<=tolerance for e in errors)/len(errors))

    def sample(self, truth, rng):
        return truth + rng.gauss(self.bias, self.sigma)

    def log_likelihood(self, observation, truth):
        if not math.isfinite(observation):
            raise ValueError("Nonfinite observation")
        return -0.5*((observation-truth-self.bias)/self.sigma)**2 - math.log(self.sigma)


def save_registry(path, models):
    Path(path).write_text(json.dumps({k:asdict(v) for k,v in models.items()}, indent=2), encoding="utf-8")


def load_registry(path):
    return {k:ResidualModel(**v) for k,v in json.loads(Path(path).read_text(encoding="utf-8")).items()}
