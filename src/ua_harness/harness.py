"""Budgeted closed loop with pluggable acoustic tools and frozen-model fallback."""
from dataclasses import dataclass, field
from typing import Protocol
import random
import math
from .program import propagate
from .control import utility

class Tool(Protocol):
    def observe(self, audio: str, action) -> float: ...

class Reasoner(Protocol):
    def answer(self, audio: str, question: str, evidence: dict) -> str: ...

@dataclass(frozen=True)
class Config:
    budget: float = 5.0
    confidence: float = 0.9
    cost_weight: float = 0.02
    predictive_samples: int = 64
    seed: int = 42
    min_ess: float = 2.0
    stability_tolerance: float = 0.05

    def __post_init__(self):
        if not all(math.isfinite(v) for v in (self.budget,self.confidence,self.cost_weight,self.min_ess,self.stability_tolerance)) or self.budget<0 or not 0<self.confidence<=1 or self.cost_weight<0 or self.predictive_samples<1 or self.min_ess<1 or self.stability_tolerance<0:
            raise ValueError("Invalid harness configuration")

@dataclass
class Result:
    answer: str | None
    distribution: dict
    stop_reason: str
    spent: float
    trace: list = field(default_factory=list)
    audio_seconds: float = 0.0
    abstained: bool = False

class Harness:
    def __init__(self, tool: Tool, config=None, reasoner: Reasoner | None=None):
        self.tool, self.config, self.reasoner = tool, config or Config(), reasoner

    def run(self, audio, question, programs, belief, actions):
        cfg, rng = self.config, random.Random(self.config.seed)
        spent, seconds, trace, previous = 0.0, 0.0, [], None
        if not programs:
            answer = self.reasoner.answer(audio, question, {}) if self.reasoner else None
            return Result(answer, {}, "program_fallback", 0, abstained=answer is None)
        while True:
            dist = propagate(programs, belief)
            best = max(dist, key=dist.get)
            stable = previous is None or max(abs(dist.get(k,0)-previous.get(k,0)) for k in dist.keys()|previous.keys()) <= cfg.stability_tolerance
            if belief.ess < cfg.min_ess:
                reason = "insufficient_particle_support"
                break
            if dist[best] >= cfg.confidence and stable:
                reason = "confident"
                break
            available = [a for a in actions if a.family not in belief.families]
            affordable = [a for a in available if spent+a.cost <= cfg.budget]
            if not affordable:
                reason = "budget" if available else "no_useful_action"
                break
            scored = [(utility(a,programs,belief,rng,cfg.predictive_samples,cfg.cost_weight),a) for a in affordable]
            value, action = max(scored,key=lambda pair:pair[0])
            if value <= 0:
                reason = "no_useful_action"
                break
            spent += action.cost
            seconds += action.audio_seconds
            try:
                observation = self.tool.observe(audio, action)
                updated = belief.update(action, observation)
            except (ValueError, OSError, RuntimeError) as exc:
                trace.append({"action":action.name,"error":str(exc),"cost":action.cost})
                reason = "tool_error"
                break
            trace.append({"action":action.name,"utility":value,"observation":observation,"before":dist,"ess":updated.ess})
            previous, belief = dist, updated
        abstained = reason == "insufficient_particle_support"
        answer = self.reasoner.answer(audio,question,{"distribution":dist,"stop_reason":reason}) if abstained and self.reasoner else None if abstained else best
        return Result(answer,dist,reason,spent,trace,seconds,abstained and answer is None)
