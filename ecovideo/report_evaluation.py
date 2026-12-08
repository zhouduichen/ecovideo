"""Write the paired quality and timing tables for an evaluation run."""

from collections import defaultdict
import csv
import json
from pathlib import Path
from random import Random
from statistics import mean, quantiles
import sys

from .run import WORKFLOWS


QUALITY = ("clip_mean", "musiq_mean", "lpips_seam_excess_mean",
           "lpips_switch_excess", "motion_pixel_mae_mean")
TIMING = ("first_chunk_latent_seconds", "generation_seconds", "decode_seconds",
          "generation_and_decode_seconds")


def write_csv(path, fields, rows):
    temporary = path.with_suffix(".tmp")
    with temporary.open("w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def clustered_deltas(clusters):
    """Average over prompt-level means and resample prompts with their seed pairs."""
    groups = [mean(values) for values in clusters.values()]
    low = high = None
    if len(groups) > 1:
        rng = Random(42)
        draws = [mean(rng.choices(groups, k=len(groups))) for _ in range(2000)]
        limits = quantiles(draws, n=1000, method="inclusive")
        low, high = limits[24], limits[974]
    return {"prompts": len(groups), "pairs": sum(map(len, clusters.values())),
            "mean_delta": mean(groups), "lower_95": low, "upper_95": high}


def paired_rows(results):
    comparisons = [(workflow, "large-only") for workflow in WORKFLOWS if workflow != "large-only"]
    comparisons.extend((("bigsmall", "bigsmall-fast"), ("specwm", "small-only")))
    for mode, reference in comparisons:
        for metric in QUALITY:
            clusters = defaultdict(list)
            for case, videos in results.items():
                current, baseline = videos[mode][metric], videos[reference][metric]
                if current is not None and baseline is not None:
                    clusters[case.rsplit("-seed-", 1)[0]].append(current - baseline)
            if not clusters:
                continue
            yield {"workflow": mode, "reference": reference, "metric": metric, **clustered_deltas(clusters)}


def main(root):
    results = {}
    for path in sorted((root / "quality").glob("*.json")):
        item = json.loads(path.read_text(encoding="utf-8"))
        if item["status"] == "complete":
            results[item["case"]] = item["videos"]
    rows = [{"case": case, "workflow": mode, **{metric: data[metric] for metric in QUALITY}}
            for case, videos in results.items() for mode, data in videos.items()]
    write_csv(root / "quality.csv", ("case", "workflow", *QUALITY), rows)
    write_csv(root / "quality-paired.csv", ("workflow", "reference", "metric", "prompts", "pairs",
              "mean_delta", "lower_95", "upper_95"), paired_rows(results))

    timing = []
    for path in sorted((root / "timing").glob("*/*.json")):
        item = json.loads(path.read_text(encoding="utf-8"))
        if "workflow" not in item:
            continue
        timing.append({"case": item["case"], "workflow": item["workflow"], "host": item["host"],
                       "gpu_pair": item["gpu_pair"], **{field: item[field] for field in TIMING},
                       "device_memory": json.dumps(item["device_memory"])})
    write_csv(root / "timing.csv", ("case", "workflow", "host", "gpu_pair", *TIMING, "device_memory"), timing)
    status = {"quality_pairs": len(results), "quality_videos": len(rows), "timing_runs": len(timing)}
    (root / "evaluation-result.json").write_text(json.dumps(status, indent=2) + "\n", encoding="utf-8")
    print(status)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
