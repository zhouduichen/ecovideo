"""Verify BigSmall step allocation on an existing paired run."""

from collections import Counter
import json
from pathlib import Path
import sys


def verify(source):
    threshold = json.loads((source / "thresholds.json").read_text())["bigsmall_threshold"]
    counts = {"bigsmall": Counter(), "bigsmall-fast": Counter()}
    cases = sorted((source / "evaluation").iterdir())
    if len(cases) != 24:
        raise ValueError(f"Expected 24 paired cases, found {len(cases)}")
    for case in cases:
        for mode, totals in counts.items():
            output = case / mode
            summary = json.loads((output / "summary.json").read_text())
            rows = [json.loads(line) for line in (output / "chunks.jsonl").read_text().splitlines()]
            if len(rows) != summary["chunks"]:
                raise ValueError(f"Incomplete chunk log at {output}")
            switch = summary.get("prompt_switch")
            skips = 0
            for index, row in enumerate(rows):
                score = row.get("change_score")
                if index == 0:
                    budget = 4
                elif mode == "bigsmall-fast":
                    budget = 0
                elif index == 1 or (switch and switch["chunk"] <= index <= switch["chunk"] + 1):
                    budget = 1
                else:
                    if score is None:
                        raise ValueError(f"Missing change score at {output}, chunk {index}")
                    budget = int(score >= threshold or skips >= 2)
                if row["chunk"] != index or (row["large_steps"], row["small_steps"]) != (budget, 4 - budget):
                    raise ValueError(f"Step allocation mismatch at {output}, chunk {index}")
                skips = skips + 1 if budget == 0 else 0
                totals[budget] += 1
    return {"paired_cases": len(cases), "large_step_budgets": counts}


if __name__ == "__main__":
    print(json.dumps(verify(Path(sys.argv[1])), indent=2))
