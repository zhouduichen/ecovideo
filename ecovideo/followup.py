"""Run matched follow-up cases with one GPU worker per device pair."""

import argparse
from copy import copy
import json
from pathlib import Path
import traceback

from .batch import publish
from .benchmark_timing import warm_backend
from .run import parse_args, run_workflow


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def jobs(baseline, plan):
    paired = baseline / "evaluation"
    originals = sorted(directory.name for directory in paired.iterdir() if directory.is_dir())
    timed = plan["specwm_timing_cases"]
    long = plan["bigsmall_long"]
    if len(originals) != 24 or not set(timed + long["cases"]) <= set(originals):
        raise ValueError("The follow-up requires all 24 original comparison cases")
    if not timed or len(set(timed)) != len(timed) or len(set(long["cases"])) != len(long["cases"]):
        raise ValueError("Follow-up case lists must be unique and include warm timing cases")
    if not 0 < long["switch_chunk"] < long["chunks"]:
        raise ValueError("The long comparison requires an in-range prompt switch")
    for index, identifier in enumerate(long["cases"]):
        summary = read(paired / identifier / "large-only" / "summary.json")
        if not summary.get("prompt_switch"):
            raise ValueError(f"The long comparison requires a switch prompt for {identifier}")
        summary["chunks"] = long["chunks"]
        summary["prompt_switch"]["chunk"] = long["switch_chunk"]
        modes = ("small-only", "bigsmall", "bigsmall-fast", "large-only")
        if index % 2:
            modes = modes[::-1]
        yield f"long-{identifier}", identifier, summary, tuple((mode, mode, False) for mode in modes)
    for identifier in timed + [name for name in originals if name not in timed]:
        summary = read(paired / identifier / "specwm" / "summary.json")
        modes = (("specwm-transition", "specwm", True),)
        if identifier in timed:
            modes += (("specwm-fixed", "specwm", False),)
            if timed.index(identifier) % 2:
                modes = modes[::-1]
        yield f"spec-{identifier}", identifier, summary, modes


def main():
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--worker", required=True)
    options, remaining = parser.parse_known_args()
    args = parse_args(remaining, require_workflow=False)
    thresholds = read(args.output / "thresholds.json")
    for directory in ("claims", "case-status", "evaluation"):
        (args.output / directory).mkdir(parents=True, exist_ok=True)

    import torch
    from .backend import Backend

    models = {"large": args.large, "small": args.small, "wan": args.wan}
    devices = {"large": args.large_device, "small": args.small_device, "aux": args.aux_device}
    backend = None
    warmed_lengths = set()
    failed = False
    for key, identifier, summary, modes in jobs(options.baseline, read(options.plan)):
        claim = args.output / "claims" / key
        try:
            claim.symlink_to(options.worker)
        except FileExistsError:
            continue
        print(f"{options.worker} claimed {key}", flush=True)
        path = args.output / "evaluation" / key
        status = args.output / "case-status" / f"{key}.json"
        settings = copy(args)
        for field in ("seed", "prompt", "prompt_switch", "chunks", "context_frames"):
            setattr(settings, field, summary.get(field))
        settings.spec_accept = thresholds["spec_accept"]
        settings.spec_reject = thresholds["spec_reject"]
        settings.bigsmall_threshold = thresholds["bigsmall_threshold"]
        settings.spec_overlap = False
        settings.spec_refine_steps = 1
        try:
            if backend is None:
                backend = Backend(args.upstream, models, devices, settings.seed, settings.context_frames)
            if backend.context_frames != settings.context_frames:
                raise ValueError("A worker requires one context window for all its cases")
            backend.seed = settings.seed
            with torch.inference_mode():
                if settings.chunks not in warmed_lengths:
                    warm_backend(backend, settings)
                    warmed_lengths.add(settings.chunks)
                backend.encode_prompt(settings.prompt)
                if settings.prompt_switch is not None:
                    backend.encode_prompt(settings.prompt_switch["prompt"])
                for device in set(devices.values()):
                    torch.cuda.synchronize(device)
                for label, mode, transition in modes:
                    settings.spec_transition_refinement = transition
                    run_workflow(settings, mode, backend, devices, path / label)
        except Exception as exc:
            failed = True
            publish(status, {"worker": options.worker, "case": identifier, "status": "failed", "error": str(exc)})
            traceback.print_exc()
        else:
            publish(status, {"worker": options.worker, "case": identifier, "status": "complete",
                             "order": [label for label, _, _ in modes]})
    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
