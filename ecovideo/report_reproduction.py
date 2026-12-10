"""Validate reproduction runs and summarize paired experiments without a GPU."""

import argparse
from collections import Counter, defaultdict
import json
import math
from pathlib import Path
from statistics import mean, median

from .batch import publish
from .report_evaluation import QUALITY, clustered_deltas
from .run import prompt_for_chunk, prompt_switches
from .verify_specwm import verify_lookahead


CONTRASTS = {
    "vbench": (
        ("bigsmall-fast", "planner-late"),
        ("bigsmall", "bigsmall-fast"),
        ("bigsmall", "large-only"),
        ("bigsmall-fast", "large-only"),
        ("small-only", "large-only"),
    ),
    "switch": (
        ("spec-transition", "spec-fixed"),
        ("spec-overlap", "spec-transition"),
        ("spec-fixed", "large-only"),
        ("spec-transition", "large-only"),
        ("bigsmall", "large-only"),
        ("small-only", "large-only"),
    ),
}
TIMES = ("generation_seconds", "generation_and_decode_seconds")
SCORE_METRICS = (*QUALITY, "clip_switch_new_minus_old")


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def read_rows(path, chunks):
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    if [row["chunk"] for row in rows] != list(range(chunks)):
        raise ValueError(f"Missing or reordered chunks in {path}")
    return rows


def finite(value, label, *, positive=False):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"Nonfinite or nonnumeric value for {label}: {value!r}")
    if positive and value <= 0:
        raise ValueError(f"Expected a positive value for {label}: {value!r}")
    return value


def switch_indices(case):
    active = case["prompt"]
    indices = set()
    for switch in prompt_switches(case.get("prompt_switch")):
        if switch["prompt"] != active:
            indices.add(switch["chunk"])
            active = switch["prompt"]
    return indices


def verify_matched(summary, case, path, context_frames=None):
    for field in ("prompt", "seed", "chunks", "prompt_switch"):
        if summary.get(field) != case.get(field):
            raise ValueError(f"Mismatched {field} at {path}")
    expected_context = case.get("context_frames", context_frames)
    if expected_context is not None and summary.get("context_frames") != expected_context:
        raise ValueError(f"Context window disagrees with the plan at {path}")


def verify_budgets(mode, rows, case, thresholds):
    transitions = switch_indices(case)
    last_transition, skips, rejects, fallback = 0, 0, 0, 0
    for index, row in enumerate(rows):
        if index in transitions:
            last_transition = index
        if mode.startswith("spec-"):
            if fallback:
                expected_route = "target-only"
                fallback -= 1
            else:
                score = finite(row.get("score"), f"{case['id']}/{mode}/{index}/score")
                if score < thresholds["spec_accept"]:
                    expected_route = "accept"
                elif score < thresholds["spec_reject"]:
                    expected_route = "refine"
                else:
                    expected_route = "reject"
                rejects = rejects + 1 if expected_route == "reject" else 0
                if rejects >= 2:
                    fallback, rejects = 4, 0
            if row["route"] != expected_route:
                raise ValueError(f"Wrong SpecWM route in {case['id']}/{mode}, chunk {index}")
            refine = 0
            target_budget = {"accept": 1, "refine": 1, "reject": 5, "target-only": 4}[expected_route]
            draft_budget = (0,) if expected_route == "target-only" else (4,)
            if expected_route == "refine":
                refine = 1 if mode == "spec-fixed" else max(1, 3 - index + last_transition)
                target_budget = 1 if refine == 1 else 1 + refine
            if mode == "spec-overlap" and row.get("lookahead") == "discarded":
                draft_budget = (4, 8)
            if row["refine_steps"] != refine or row["small_steps"] not in draft_budget:
                raise ValueError(f"Wrong SpecWM refinement or draft budget in {case['id']}/{mode}, chunk {index}")
        else:
            if mode == "small-only":
                target_budget = 0
            elif mode == "large-only":
                target_budget = 4
            elif mode == "bigsmall-fast":
                target_budget = 4 if index == 0 else 0
            elif mode == "planner-late":
                target_budget = 4 if index == len(rows) - 1 else 0
            elif mode == "bigsmall":
                if index == 0:
                    target_budget = 4
                elif index == 1 or index in transitions or index - 1 in transitions:
                    target_budget = 1
                else:
                    score = finite(row.get("change_score"), f"{case['id']}/{mode}/{index}/change_score")
                    target_budget = int(score >= thresholds["bigsmall_threshold"] or skips >= 2)
            else:
                raise ValueError(f"Unknown mode {mode}")
            if row["small_steps"] != 4 - target_budget:
                raise ValueError(f"Wrong small-model budget in {case['id']}/{mode}, chunk {index}")
            skips = skips + 1 if target_budget == 0 else 0
        if row["large_steps"] != target_budget:
            raise ValueError(f"Wrong large-model budget in {case['id']}/{mode}, chunk {index}")


def validate_case(path, case, thresholds, context_frames=None):
    if "spec-overlap" in case["modes"] and "spec-transition" not in case["modes"]:
        raise ValueError(f"Missing serial SpecWM control at {path}")
    manifest = read(path / "case.json")
    if manifest["case"] != case["id"] or Counter(manifest["order"]) != Counter(case["modes"]):
        raise ValueError(f"Bad manifest pairing at {path}")
    if not manifest["worker"]:
        raise ValueError(f"Missing worker at {path}")
    results, logs, contexts = {}, {}, set()
    for mode in case["modes"]:
        folder = path / mode
        summary = read(folder / "summary.json")
        verify_matched(summary, case, folder, context_frames)
        workflow = "specwm" if mode.startswith("spec-") else "bigsmall-fast" if mode == "planner-late" else mode
        if summary["workflow"] != workflow:
            raise ValueError(f"Wrong workflow implementation at {folder}")
        contexts.add(summary["context_frames"])
        if mode == "planner-late" and summary.get("plan_at", 0) != case["chunks"] - 1:
            raise ValueError(f"Wrong late-planning placement at {folder}")
        if mode.startswith("spec-"):
            refinement = 1 if mode == "spec-fixed" else "transition"
            if summary.get("spec_refinement") != refinement or summary.get("spec_overlap") is not (mode == "spec-overlap"):
                raise ValueError(f"Wrong SpecWM refinement or overlap flag at {folder}")
        if summary["frames"] != 12 * case["chunks"] - 3 or (folder / "sample.mp4").stat().st_size == 0:
            raise ValueError(f"Missing video or unexpected frame count at {folder}")
        rows = read_rows(folder / "chunks.jsonl", case["chunks"])
        verify_budgets(mode, rows, case, thresholds)
        logs[mode] = rows
        results[mode] = {
            **{key: finite(summary[key], f"{folder}/{key}", positive=True) for key in TIMES},
            "target_steps": sum(row["large_steps"] for row in rows),
            "draft_steps": sum(row["small_steps"] for row in rows),
            "routes": dict(Counter(row["route"] for row in rows)),
        }
    if len(contexts) != 1:
        raise ValueError(f"Context window differs across the modes in {path}")
    if "spec-overlap" in logs:
        serial, overlap = logs["spec-transition"], logs["spec-overlap"]
        for left, right in zip(serial, overlap):
            for key in ("latent_sha256", "route", "refine_steps", "large_steps"):
                if left.get(key) is None or left[key] != right.get(key):
                    raise ValueError(f"Serial/overlap {key} mismatch at {path}, chunk {left['chunk']}")
        try:
            verify_lookahead(overlap)
        except RuntimeError as exc:
            raise ValueError(f"{exc} in {path / 'spec-overlap'}") from exc
        results["spec-overlap"].update({
            "matching_commits": len(overlap),
            "reused_drafts": sum(bool(row.get("draft_reused")) for row in overlap),
            "discarded_lookaheads": sum(row.get("lookahead") == "discarded" for row in overlap),
            "discarded_drafts_executed": sum(row["small_steps"] > 4 for row in overlap),
        })
    return {"worker": manifest["worker"], "order": manifest["order"], "modes": results,
            "context_frames": next(iter(contexts))}


def as_score(value):
    if isinstance(value, list):
        values = [item for child in value if (item := as_score(child)) is not None]
        return mean(values) if values else None
    if isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value):
        return value
    return None


def paired_estimate(clusters):
    result = clustered_deltas(clusters)
    if len(clusters) < 3:
        result.update(lower_95=None, upper_95=None)
    return result


def paired_contrasts(cases):
    contrasts = {}
    for suite, comparisons in CONTRASTS.items():
        for mode, reference in comparisons:
            paired = [case for case in cases if case["suite"] == suite and mode in case["modes"] and reference in case["modes"]]
            if not paired:
                continue
            pairs = [(case["modes"][mode], case["modes"][reference]) for case in paired]
            times = {}
            for key in TIMES:
                clusters = defaultdict(list)
                for case, (left, right) in zip(paired, pairs):
                    clusters[case["prompt"]].append(left[key] - right[key])
                times[key] = {
                    "mode_median": median(left[key] for left, _ in pairs),
                    "reference_median": median(right[key] for _, right in pairs),
                    "median_delta": median(left[key] - right[key] for left, right in pairs),
                    "median_speedup": median(right[key] / left[key] for left, right in pairs),
                    "paired_delta": paired_estimate(clusters),
                }
            quality = {}
            for metric in SCORE_METRICS:
                clusters = defaultdict(list)
                for case in paired:
                    scores = case.get("scores", {})
                    value = as_score(scores.get(mode, {}).get(metric))
                    baseline = as_score(scores.get(reference, {}).get(metric))
                    if value is not None and baseline is not None:
                        clusters[case["prompt"]].append(value - baseline)
                if clusters:
                    quality[metric] = paired_estimate(clusters)
            contrasts[f"{suite}/{mode}-vs-{reference}"] = {
                "pairs": len(pairs),
                "timing_seconds": times,
                "median_target_step_delta": median(left["target_steps"] - right["target_steps"] for left, right in pairs),
                "quality_delta": quality,
            }
    return contrasts


def positive_count(value, label):
    if type(value) is not int or value <= 0:
        raise ValueError(f"Expected a positive integer for {label}: {value!r}")
    return value


def codec_measurements(row, quantization, label):
    payload = positive_count(row["payload_bytes"], f"{label}/payload bytes")
    mae = finite(row["latent_mae"], f"{label}/latent MAE")
    rmse = finite(row["latent_rmse"], f"{label}/latent RMSE")
    if mae < 0 or rmse < 0 or (mae > rmse and not math.isclose(mae, rmse, abs_tol=1e-12)):
        raise ValueError(f"Invalid latent error at {label}")
    # Float64 residual subtraction/addition can round even when coding is lossless.
    if quantization == 0 and max(mae, rmse) > 1e-8:
        raise ValueError(f"Lossless codec roundtrip error exceeds tolerance at {label}")
    return payload, mae, rmse


def validate_codec(path, case, result, quantizations):
    rows = read_rows(path.parent / "chunks.jsonl", case["chunks"])
    samples = []
    totals_by_q = defaultdict(lambda: defaultdict(lambda: [0, 0.0, 0.0]))
    for row in rows:
        label = f"{path.parent}/chunk {row['chunk']}"
        prompt = prompt_for_chunk(case["prompt"], case.get("prompt_switch"), row["chunk"])
        if row.get("case_id") != case["id"] or row.get("seed") != case["seed"] or row.get("prompt") != prompt:
            raise ValueError(f"Mismatched probe input at {label}")
        count = positive_count(row["latent_values"], f"{label}/latent values")
        samples.append(count)
        measurements = row["quantization_results"]
        if [item["quantization"] for item in measurements] != quantizations:
            raise ValueError(f"Mismatched quantization sweep at {label}")
        for entry in measurements:
            q = entry["quantization"]
            for variant in ("residual", "full"):
                payload, mae, rmse = codec_measurements(entry[variant], q, f"{label}/{variant}/{q}")
                values = totals_by_q[q][variant]
                values[0] += payload
                values[1] += count * mae
                values[2] += count * rmse ** 2

    total_count = sum(samples)
    if positive_count(result["latent_values"], f"{path}/latent values") != total_count:
        raise ValueError(f"Summary latent count differs from probe chunks at {path}")
    for entry in result["quantization_results"]:
        q = entry["quantization"]
        for variant in ("residual", "full"):
            payload, mae, rmse = codec_measurements(entry[variant], q, f"{path}/{variant}/{q}")
            raw_payload, raw_abs, raw_sq = totals_by_q[q][variant]
            if (payload != raw_payload or not math.isclose(mae, raw_abs / total_count, rel_tol=1e-9, abs_tol=1e-12)
                    or not math.isclose(rmse, math.sqrt(raw_sq / total_count), rel_tol=1e-9, abs_tol=1e-12)):
                raise ValueError(f"Summary codec totals differ from probe chunks at {path}/{variant}/{q}")


def codec_summary(run, plan):
    cases = []
    missing = []
    quantizations = plan.get("codec_quantizations", [])
    for case in plan.get("codec_cases", []):
        path = run / "codec" / case["id"] / "summary.json"
        if not path.is_file():
            missing.append(case["id"])
            continue
        result = read(path)
        verify_matched(result, case, path, plan.get("context_frames"))
        if result["case_id"] != case["id"] or result["byte_scope"] != "codec_payload" or result["history_policy"] != "full_14b_clean":
            raise ValueError(f"Mismatched LatentDuet probe scope at {path}")
        if [item["quantization"] for item in result["quantization_results"]] != quantizations:
            raise ValueError(f"Mismatched quantization sweep at {path}")
        validate_codec(path, case, result, quantizations)
        result["prompt_cluster"] = case["prompt"]
        cases.append(result)

    aggregates = []
    for index, quantization in enumerate(quantizations if cases else []):
        latent_values = sum(finite(case["latent_values"], "codec latent values", positive=True) for case in cases)
        aggregate = {"quantization": quantization, "cases": len(cases)}
        for variant in ("residual", "full"):
            weighted = [(case["latent_values"], case["quantization_results"][index][variant]) for case in cases]
            aggregate[variant] = {
                "payload_bytes": sum(finite(row["payload_bytes"], "codec bytes", positive=True) for _, row in weighted),
                "latent_mae": sum(weight * finite(row["latent_mae"], "codec MAE") for weight, row in weighted) / latent_values,
                "latent_rmse": math.sqrt(sum(weight * finite(row["latent_rmse"], "codec RMSE") ** 2 for weight, row in weighted) / latent_values),
            }
        aggregate["residual_byte_saving"] = 1 - aggregate["residual"]["payload_bytes"] / aggregate["full"]["payload_bytes"]
        savings = defaultdict(list)
        for case in cases:
            result = case["quantization_results"][index]
            share = 1 - result["residual"]["payload_bytes"] / result["full"]["payload_bytes"]
            if not math.isclose(share, result["residual_byte_saving"], abs_tol=1e-12):
                raise ValueError(f"Inconsistent payload savings for {case['case_id']}")
            savings[case["prompt_cluster"]].append(share)
        aggregate["paired_saving"] = paired_estimate(savings)
        aggregates.append(aggregate)
    return {"cases": [case["case_id"] for case in cases], "missing": missing, "quantizations": aggregates}


def verify_scores(path, case):
    scores = read(path)
    if set(scores) != set(case["modes"]):
        raise ValueError(f"Mismatched scored modes at {path}")
    for mode, measurements in scores.items():
        for name in ("clip_mean", "musiq_mean"):
            finite(measurements.get(name), f"{path}/{mode}/{name}")
        if case.get("original_prompt") is not None and measurements.get("clip_text") != case["original_prompt"]:
            raise ValueError(f"CLIP text disagrees with the plan at {path}/{mode}")
    return scores


def report(run, plan):
    completed, pending, unscored = [], [], []
    for case in plan["cases"]:
        path = run / "cases" / case["id"]
        if not (path / "case.json").is_file() or any(
            not (path / mode / name).is_file()
            for mode in case["modes"] for name in ("summary.json", "chunks.jsonl", "sample.mp4")
        ):
            pending.append(case["id"])
            continue
        result = validate_case(path, case, plan["thresholds"], plan.get("context_frames"))
        result.update(id=case["id"], suite=case["suite"], prompt=case["prompt"], seed=case["seed"])
        score_path = run / "scores" / f"{case['id']}.json"
        if score_path.is_file():
            result["scores"] = verify_scores(score_path, case)
        else:
            unscored.append(case["id"])
        completed.append(result)
    codec = codec_summary(run, plan)
    overlap = [case["modes"]["spec-overlap"] for case in completed if "spec-overlap" in case["modes"]]
    return {
        "progress": {
            "expected_video_cases": len(plan["cases"]),
            "complete_video_cases": len(completed),
            "complete_videos": sum(len(case["modes"]) for case in completed),
            "scored_video_cases": len(completed) - len(unscored),
            "pending_video_cases": pending,
            "unscored_video_cases": unscored,
            "complete_codec_cases": len(codec["cases"]),
            "pending_codec_cases": codec["missing"],
        },
        "cases": completed,
        "contrasts": paired_contrasts(completed),
        "spec_overlap": {"pairs": len(overlap), **{
            key: sum(row[key] for row in overlap)
            for key in ("matching_commits", "reused_drafts", "discarded_lookaheads", "discarded_drafts_executed")
        }},
        "latentduet_codec": codec,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--allow-partial", action="store_true")
    args = parser.parse_args()
    result = report(args.run, read(args.plan))
    complete = not any(result["progress"][key] for key in (
        "pending_video_cases", "unscored_video_cases", "pending_codec_cases"
    ))
    if not complete and not args.allow_partial:
        raise SystemExit(f"Reproduction incomplete: {result['progress']}")
    publish(args.output or args.run / "reproduction-results.json", result)
    print(json.dumps(result["progress"], ensure_ascii=False))


if __name__ == "__main__":
    main()
