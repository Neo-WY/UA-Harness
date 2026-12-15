"""JSON experiment runner. Recorded observations are supplied by tool adapters."""
import argparse
import json
from pathlib import Path
from dataclasses import asdict
from .belief import Belief
from .calibration import ResidualModel
from .control import Action
from .program import Program
from .harness import Harness, Config

class RecordedTool:
    def __init__(self, observations): self.observations = observations
    def observe(self, audio, action):
        if action.name not in self.observations: raise RuntimeError("Missing recorded tool output")
        return self.observations[action.name]

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("experiment", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    data = json.loads(args.experiment.read_text(encoding="utf-8"))
    actions = [Action(**{**a,"model":ResidualModel(**a["model"])}) for a in data.get("actions",[])]
    result = Harness(RecordedTool(data.get("observations",{})),Config(**data.get("config",{}))).run(
        data.get("audio",""),data.get("question",""),[Program(**p) for p in data.get("programs",[])],
        Belief(**data["belief"]),actions)
    output = json.dumps(asdict(result),ensure_ascii=False,indent=2)
    if args.output: args.output.write_text(output,encoding="utf-8")
    else: print(output)

if __name__ == "__main__": main()
