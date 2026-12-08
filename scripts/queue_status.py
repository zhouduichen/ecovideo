import csv
import json
from pathlib import Path
import sys


if sys.argv[1] == "abandoned":
    worker = sys.argv[2]
    for claim in Path("claims").iterdir():
        if str(claim.readlink()) != worker:
            continue
        status = Path("case-status") / f"{claim.name}.json"
        try:
            with status.open("x", encoding="utf-8") as output:
                json.dump({"status": "failed", "worker": worker, "error": "Worker exited during case"}, output)
        except FileExistsError:
            pass
else:
    statuses = {path.stem: json.loads(path.read_text()) for path in Path("case-status").glob("*.json")}
    rows = [json.loads(path.read_text()) | {"case": path.parent.parent.name}
            for path in sorted(Path("evaluation").glob("*/*/summary.json"))]
    fields = ["case", "workflow", "seed", "chunks", "frames", "wall_seconds", "generation_seconds", "peak_reserved_mib"]
    with Path("results.csv").open("w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    complete = sum(item["status"] == "complete" for item in statuses.values())
    report = {"complete_cases": complete, "failed_cases": len(statuses) - complete, "videos": len(rows)}
    Path("run-result.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(report)
