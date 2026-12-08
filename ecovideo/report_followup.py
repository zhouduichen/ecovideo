"""Verify the paired case outputs and summarize the extended TCP trials."""

import argparse
from collections import Counter, defaultdict
import filecmp
from pathlib import Path
from statistics import median, quantiles

from .followup import jobs, read
from .report_evaluation import QUALITY, clustered_deltas
from .score_quality import publish
from .verify_bigsmall import verify_case
from .verify_duet import read_log


def case_rows(path, reference):
    summary = read(path / "summary.json")
    for field in ("seed", "prompt", "prompt_switch", "chunks", "context_frames"):
        if summary.get(field) != reference.get(field):
            raise ValueError(f"Mismatched {field} in {path}")
    rows = read_log(path / "chunks.jsonl")
    if [row["chunk"] for row in rows] != list(range(summary["chunks"])):
        raise ValueError(f"Missing or reordered chunks in {path}")
    if summary["frames"] != 12 * summary["chunks"] - 3:
        raise ValueError(f"Unexpected video length in {path}")
    return summary, rows


def route_budget(rows, profile, switch):
    if profile == "transition" and any("refine_steps" not in row for row in rows):
        raise ValueError("Transition run is missing its applied refinement budgets")
    transition = 0
    for row in rows:
        index = row["chunk"]
        if switch is not None and index == switch["chunk"]:
            transition = index
        route = row["route"]
        steps = max(1, 3 - index + transition) if profile == "transition" else 1
        budget = {"accept": 1, "refine": 1 if steps == 1 else 1 + steps, "reject": 5, "target-only": 4}[route]
        if row["large_steps"] != budget or (route == "refine" and row.get("refine_steps", steps) != steps):
            raise ValueError(f"Incorrect {profile} target budget at chunk {index}")
    return {"routes": Counter(row["route"] for row in rows),
            "refine_steps": Counter(row.get("refine_steps", 1) for row in rows if row["route"] == "refine"),
            "large_steps": sum(row["large_steps"] for row in rows)}


def quality_deltas(current, reference):
    return {field: current[field] - reference[field] if current[field] is not None and reference[field] is not None else None
            for field in QUALITY}


def summarize_specwm(cases):
    quality = {}
    for metric in QUALITY:
        prompts = defaultdict(list)
        for case in cases:
            value = case["quality_delta"][metric]
            if value is not None:
                prompts[case["case"].rsplit("-seed-", 1)[0]].append(value)
        if prompts:
            quality[metric] = clustered_deltas(prompts)

    budgets = {}
    for policy in ("fixed", "transition"):
        routes = Counter()
        refinement = Counter()
        steps = 0
        for case in cases:
            result = case[policy]
            routes.update(result["routes"])
            refinement.update(result["refine_steps"])
            steps += result["large_steps"]
        budgets[policy] = {"routes": routes, "refine_steps": refinement, "large_steps": steps}

    warm = [case["warm_timing"] for case in cases if "warm_timing" in case]
    return {"cases": cases, "quality_summary": quality, "budgets": budgets,
            "video_matches_fixed": sum(case["video_matches_fixed"] for case in cases),
            "warm_timing_summary": {"pairs": len(warm),
                                    "median_delta_seconds": median(row["transition_seconds"] - row["fixed_seconds"] for row in warm)}}


def verify_stream(run, scenario, config):
    from imageio_ffmpeg import count_frames_and_secs

    stage = run / "stream" / scenario
    chunks = config["chunks"]
    delays = {int(chunk) for chunk in config["delay_seconds"]} if scenario == "faults" else set()
    drops = set(config["drop_chunks"]) if scenario == "faults" else set()
    for role in ("edge", "cloud"):
        if (stage / f"{role}-exit").read_text().strip() != "0":
            raise ValueError(f"The {scenario} {role} worker failed")
    edge = read_log(stage / "duet-edge" / "stream.jsonl")
    cloud = read_log(stage / "duet-cloud" / "stream.jsonl")
    edge_rows = [row for row in edge if "route" in row]
    cloud_rows = [row for row in cloud if "route" in row]
    if len(edge_rows) != chunks or len(cloud_rows) != chunks:
        raise ValueError(f"Incomplete {scenario} stream")
    for index, (left, right) in enumerate(zip(edge_rows, cloud_rows)):
        expected = "fallback" if index in delays or index in drops else "corrected"
        if not (left["chunk"] == right["chunk"] == index and left["route"] == right["route"] == expected
                and left["history"] == right["history"] and right["verified"]):
            raise ValueError(f"Unexpected {scenario} commit at chunk {index}: {left}, {right}")
        if (right["payload_bytes"] > 0) != (index not in drops):
            raise ValueError(f"Unexpected {scenario} payload at chunk {index}")
        if left["received_bytes"] != (right["payload_bytes"] if expected == "corrected" else 0):
            raise ValueError(f"Unexpected {scenario} received bytes at chunk {index}")
    if {row["chunk"] for row in edge if row.get("event") == "discarded"} != delays:
        raise ValueError(f"Wrong set of discarded corrections in {scenario}")
    final = edge_rows[-1]["history"]
    if not any(row.get("event") == "shared_history_verified" and row["history"] == final
               and row["chunks"] == chunks for row in edge):
        raise ValueError(f"Missing final shared history in {scenario}")
    frames, _ = count_frames_and_secs(str(stage / "duet-edge" / "sample.mp4"))
    if frames != chunks * 12 - 3:
        raise ValueError(f"Wrong number of {scenario} video frames")
    hosts = {}
    for role in ("edge", "cloud"):
        host = [line.split()[1] for line in (run / "workers" / f"duet-{role}.log").read_text().splitlines()
                if len(line.split()) == 5 and line.split()[2:4] == [role, scenario]]
        if len(host) != 1:
            raise ValueError(f"Missing host log for {scenario} {role}")
        hosts[role] = host[0]
    if hosts["edge"] == hosts["cloud"]:
        raise ValueError(f"The {scenario} trial did not use two physical hosts")
    times = [row["commit_seconds"] for row in edge_rows]
    return {"hosts": hosts, "frames": frames, "history": final, "commits": edge_rows,
            "cloud_payload_bytes": sum(row["payload_bytes"] for row in cloud_rows),
            "committed_payload_bytes": sum(row["received_bytes"] for row in edge_rows),
            "median_commit_seconds": median(times), "p95_commit_seconds": quantiles(times, n=100, method="inclusive")[94]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--plan", type=Path, required=True)
    args = parser.parse_args()
    plan = read(args.plan)
    thresholds = read(args.run / "thresholds.json")
    if thresholds != read(args.baseline / "thresholds.json"):
        raise ValueError("Follow-up thresholds differ from the original calibration")
    threshold = thresholds["bigsmall_threshold"]
    spec = []
    long = []
    for key, identifier, reference, modes in jobs(args.baseline, plan):
        status = read(args.run / "case-status" / f"{key}.json")
        if status["status"] != "complete":
            raise ValueError(f"Unfinished generation for {key}")
        quality = read(args.run / "quality" / f"{key}.json")["metrics"]
        path = args.run / "evaluation" / key
        if key.startswith("spec-"):
            existing = args.baseline / "evaluation" / identifier / "specwm"
            _, fixed_rows = case_rows(existing, reference)
            adaptive, rows = case_rows(path / "specwm-transition", reference)
            switch = reference.get("prompt_switch")
            item = {"case": identifier, "fixed": route_budget(fixed_rows, "fixed", switch),
                    "transition": route_budget(rows, "transition", switch),
                    "video_matches_fixed": filecmp.cmp(existing / "sample.mp4", path / "specwm-transition/sample.mp4", shallow=False),
                    "quality_delta": quality_deltas(quality["specwm-transition"], quality["specwm-fixed"])}
            if identifier in plan["specwm_timing_cases"]:
                fixed, _ = case_rows(path / "specwm-fixed", reference)
                item["warm_timing"] = {"fixed_seconds": fixed["generation_seconds"],
                                       "transition_seconds": adaptive["generation_seconds"], "worker": status["worker"],
                                       "fixed_matches_archived": filecmp.cmp(existing / "sample.mp4",
                                                                             path / "specwm-fixed/sample.mp4", shallow=False)}
            spec.append(item)
        else:
            case = {"case": identifier, "workflows": {}}
            for label, mode, _ in modes:
                summary, rows = case_rows(path / label, reference)
                result = {"seconds": summary["generation_seconds"], "quality": quality[label],
                          "large_steps": sum(row["large_steps"] for row in rows)}
                if mode.startswith("bigsmall"):
                    result["step_budgets"] = verify_case(path / label, mode, threshold)
                case["workflows"][label] = result
            long.append(case)
    result = {"specwm": summarize_specwm(spec), "bigsmall": long,
              "latentduet": {scenario: verify_stream(args.run, scenario, plan["latentduet"]) for scenario in ("clean", "faults")}}
    publish(args.run / "followup-results.json", result)
    print(f"Verified {len(spec)} SpecWM pairs, {len(long)} BigSmall pairs, and two LatentDuet physical-host trials.")


if __name__ == "__main__":
    main()
