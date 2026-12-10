"""Calibrate on held-out prompts and run paired cases with warmed models."""

import argparse
from copy import copy
import json
from pathlib import Path
from statistics import quantiles
import traceback

from .run import WORKFLOWS, parse_args, run_workflow


def publish(path, data):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def load_suite(path, chunks):
    suite = json.loads(path.read_text(encoding="utf-8"))
    calibration = suite["calibration"]
    evaluation = suite["evaluation"]
    prompts = [case["prompt"] for case in evaluation]
    if not calibration or not evaluation or set(calibration) & set(prompts):
        raise ValueError("Use distinct calibration and evaluation prompts")
    if len(set(prompts)) != len(prompts) or len(set(suite["seeds"])) != len(suite["seeds"]):
        raise ValueError("Evaluation prompts and seeds must be unique")
    for case in evaluation:
        switch = case.get("switch")
        if switch is not None and not 0 < switch["chunk"] < chunks:
            raise ValueError("Prompt switches must occur within the rollout")
    return suite


def calibrate(args, suite, backend, devices):
    settings = copy(args)
    settings.seed = suite["calibration_seed"]
    settings.spec_force = "accept"
    settings.skip_video = True
    settings.collect_changes = True
    backend.seed = settings.seed
    scores, changes = [], []
    for index, settings.prompt in enumerate(suite["calibration"], start=1):
        output = args.output / "calibration" / f"prompt-{index:02d}"
        print(f"Calibrating prompt {index}/{len(suite['calibration'])}", flush=True)
        run_workflow(settings, "specwm", backend, devices, output)
        for line in (output / "chunks.jsonl").read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            scores.append(row["score"])
            if "calibration_change_score" in row:
                changes.append(row["calibration_change_score"])

    spec = quantiles(scores, n=100, method="inclusive")
    thresholds = {
        "spec_accept": spec[69],
        "spec_reject": spec[89],
        "bigsmall_threshold": quantiles(changes, n=100, method="inclusive")[69],
        "spec_samples": len(scores),
        "bigsmall_samples": len(changes),
    }
    if thresholds["spec_accept"] >= thresholds["spec_reject"]:
        raise ValueError("SpecWM calibration produced indistinguishable thresholds")
    publish(args.output / "thresholds.json", thresholds)
    print(f"Calibration complete {json.dumps(thresholds)}", flush=True)


def evaluate(args, suite, backend, devices, worker):
    settings = copy(args)
    thresholds = json.loads((args.output / "thresholds.json").read_text(encoding="utf-8"))
    settings.spec_accept = thresholds["spec_accept"]
    settings.spec_reject = thresholds["spec_reject"]
    settings.spec_force = None
    settings.bigsmall_threshold = thresholds["bigsmall_threshold"]
    claims = args.output / "claims"
    statuses = args.output / "case-status"
    claims.mkdir(exist_ok=True)
    statuses.mkdir(exist_ok=True)
    completed = []
    failed = []
    for index, case in enumerate(suite["evaluation"], start=1):
        for seed in suite["seeds"]:
            identifier = f"prompt-{index:02d}-seed-{seed}"
            claim = claims / identifier
            try:
                claim.symlink_to(worker)
            except FileExistsError:
                continue
            status = statuses / f"{identifier}.json"
            print(f"{worker} claimed {identifier}", flush=True)
            backend.seed = settings.seed = seed
            settings.prompt = case["prompt"]
            settings.prompt_switch = case.get("switch")
            outputs = args.output / "evaluation" / identifier
            try:
                for mode in WORKFLOWS:
                    print(f"{identifier} {mode}", flush=True)
                    run_workflow(settings, mode, backend, devices, outputs / mode)
            except Exception as exc:
                failed.append(identifier)
                publish(status, {"worker": worker, "status": "failed", "error": str(exc)})
                traceback.print_exc()
            else:
                completed.append(identifier)
                publish(status, {"worker": worker, "status": "complete", "workflows": list(WORKFLOWS)})
    publish(args.output / f"{worker}-result.json", {"completed": completed, "failed": failed})
    if failed:
        raise SystemExit(1)


def main():
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    parser.add_argument("--suite", type=Path, required=True)
    parser.add_argument("--worker", required=True)
    parser.add_argument("--calibrate", action="store_true")
    options, remaining = parser.parse_known_args()
    args = parse_args(remaining, require_workflow=False)
    suite = load_suite(options.suite, args.chunks)
    import torch
    from .backend import Backend

    models = {"large": args.large, "small": args.small, "wan": args.wan}
    devices = {"large": args.large_device, "small": args.small_device, "aux": args.aux_device}
    for device in set(devices.values()):
        torch.zeros(1, device=device, dtype=torch.bfloat16).cpu()
    print(f"Starting {options.worker} on {devices}", flush=True)
    backend = Backend(args.upstream, models, devices, args.seed, context_frames=args.context_frames)
    if options.calibrate:
        calibrate(args, suite, backend, devices)
    evaluate(args, suite, backend, devices, options.worker)


if __name__ == "__main__":
    main()
