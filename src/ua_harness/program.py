"""Restricted declarative DSL. No eval, exec, or generated Python execution."""
from dataclasses import dataclass
import math
import re

OPS = {"ARGMIN", "ARGMAX", "BEFORE", "AFTER", "OVERLAP", "COUNT", "START", "END", "DURATION", "MEAN_PITCH", "TEMPO", "COMPARE"}

@dataclass(frozen=True)
class Program:
    op: str
    variables: tuple[str, ...]
    probability: float = 1.0

    def __post_init__(self):
        if self.op not in OPS or not self.variables or not math.isfinite(self.probability) or self.probability < 0:
            raise ValueError("Invalid program")
        if isinstance(self.variables, str) or any(not isinstance(v, str) or not re.fullmatch(r"[a-zA-Z_][a-zA-Z0-9_.]*", v) for v in self.variables):
            raise ValueError("Invalid variable identifier")
        object.__setattr__(self, "variables", tuple(self.variables))
        arity = {"BEFORE":2,"AFTER":2,"OVERLAP":4,"DURATION":2,"COMPARE":2}
        if self.op in arity and len(self.variables) != arity[self.op]:
            raise ValueError("Invalid operator arity")
        if self.op in {"COUNT","START","END","MEAN_PITCH","TEMPO"} and len(self.variables)!=1:
            raise ValueError("Scalar operator requires one variable")

    def execute(self, state):
        v = [state[k] for k in self.variables]
        if self.op == "DURATION" and v[1] < v[0]:
            raise ValueError("End precedes start")
        if self.op == "OVERLAP" and (v[1] < v[0] or v[3] < v[2]):
            raise ValueError("Invalid event interval")
        if self.op in {"ARGMIN", "ARGMAX"}:
            best = (min if self.op == "ARGMIN" else max)(v)
            matches = [k for k,x in zip(self.variables,v) if x == best]
            return matches[0] if len(matches)==1 else "tie"
        if self.op == "BEFORE": return str(v[0] < v[1]).lower()
        if self.op == "AFTER": return str(v[0] > v[1]).lower()
        if self.op == "OVERLAP": return str(max(v[0],v[2]) < min(v[1],v[3])).lower()
        if self.op == "DURATION": return str(v[1]-v[0])
        if self.op == "COMPARE": return "higher" if v[0]>v[1] else "lower" if v[0]<v[1] else "tie"
        if self.op == "COUNT" and (v[0]<0 or int(v[0])!=v[0]):
            raise ValueError("Count particles must be nonnegative integers")
        return str(int(v[0])) if self.op == "COUNT" else str(v[0])


def compile_question(question):
    """Conservative compiler: explicit DSL only; unsupported language falls back."""
    match = re.fullmatch(r"([A-Z_]+)\(([a-zA-Z0-9_., ]+)\)", question.strip())
    if not match:
        return []
    try:
        return [Program(match[1], tuple(s.strip() for s in match[2].split(",")))]
    except ValueError:
        return []


def propagate(programs, belief):
    programs = [p for p in programs if p.probability > 0]
    if not programs:
        raise ValueError("Empty program posterior")
    scale = max(p.probability for p in programs)
    total = math.fsum(p.probability / scale for p in programs)
    result = {}
    for program in programs:
        for state, weight in zip(belief.particles, belief.weights):
            if weight == 0:
                continue
            answer = program.execute(state)
            result[answer] = result.get(answer,0) + weight*(program.probability/scale)/total
    normalizer = math.fsum(result.values())
    return {answer: mass / normalizer for answer, mass in result.items()}


def entropy(distribution):
    return -sum(p*math.log(p) for p in distribution.values() if p>0)
