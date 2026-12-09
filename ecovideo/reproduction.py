"""Run matched workflow and codec cases from a shared experiment plan."""

import argparse
from copy import copy
import json
from pathlib import Path
import re
from tempfile import mkdtemp
import traceback

from .batch import publish
from .benchmark_timing import warm_backend
from .run import parse_args, prompt_switches, run_workflow


MODELS = {
    "large-only": "large-only",
    "small-only": "small-only",
    "bigsmall": "bigsmall",
    "bigsmall-fast": "bigsmall-fast",
    "planner-late": "bigsmall-fast",
    "spec-fixed": "specwm",
    "spec-transition": "specwm",
    "spec-overlap": "specwm",
}


def configure(args, plan, case):
    settings = copy(args)
    for field in ("seed", "prompt", "prompt_switch", "chunks"):
        setattr(settings, field, case[field])
    for field in ("bigsmall_threshold", "spec_accept", "spec_reject"):
        setattr(settings, field, plan["thresholds"][field])
    settings.spec_force = None
    settings.spec_refine_steps = 1
    settings.skip_video = False
    return settings


def generate_case(case, settings, backend, devices, output, worker, ordinal):
    switches = prompt_switches(settings.prompt_switch)
    for prompt in (settings.prompt, *(event["prompt"] for event in switches)):
        backend.encode_prompt(prompt)

    modes = case["modes"]
    offset = ordinal % len(modes)
    order = modes[offset:] + modes[:offset]
    for variant in order:
        settings.plan_at = settings.chunks - 1 if variant == "planner-late" else 0
        settings.spec_transition_refinement = variant in ("spec-transition", "spec-overlap")
        settings.spec_overlap = variant == "spec-overlap"
        print(f"{case['id']} starting {variant}", flush=True)
        run_workflow(settings, MODELS[variant], backend, devices, output / variant)
    publish(output / "case.json", {"case": case["id"], "worker": worker, "order": order})


def load_jobs(plan):
    jobs = [("cases", case) for case in plan["cases"]]
    codecs = [("codec", case) for case in plan["codec_cases"]]
    # Get one codec and one switch observation early while keeping cases paired.
    switches = [job for job in jobs if job[1]["suite"] == "switch"]
    short = [job for job in jobs if job[1]["suite"] != "switch"]
    jobs = codecs[:1] + switches[:1] + short[:4] + codecs[1:] + switches[1:] + short[4:]
    if not jobs or len({case["id"] for _, case in jobs}) != len(jobs):
        raise ValueError("The plan must contain uniquely named jobs")
    for kind, case in jobs:
        if not re.fullmatch(r"[a-z0-9][a-z0-9-]*", case["id"]) or case["chunks"] < 1:
            raise ValueError(f"Invalid case ID or chunk count: {case['id']}")
        indexes = [event["chunk"] for event in prompt_switches(case["prompt_switch"])]
        if indexes != sorted(set(indexes)) or any(not 1 <= i < case["chunks"] for i in indexes):
            raise ValueError(f"Invalid prompt schedule in {case['id']}")
        if kind == "cases":
            modes = case["modes"]
            if not modes or len(set(modes)) != len(modes) or not set(modes) <= MODELS.keys():
                raise ValueError(f"Invalid workflows in {case['id']}")
    return jobs


def main(argv=None):
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--worker", required=True)
    options, remaining = parser.parse_known_args(argv)
    args = parse_args(remaining, require_workflow=False)
    plan = json.loads(options.plan.read_text(encoding="utf-8"))
    jobs = load_jobs(plan)

    import torch
    from .backend import Backend
    from .codec_probe import run_probe

    models = {"large": args.large, "small": args.small, "wan": args.wan}
    devices = {"large": args.large_device, "small": args.small_device, "aux": args.aux_device}
    for name in ("cases", "codec", "claims", "attempts"):
        (args.output / name).mkdir(parents=True, exist_ok=True)

    backend = None
    warmed_lengths = set()
    failed = False
    for ordinal, (kind, case) in enumerate(jobs):
        identifier = case["id"]
        destination = args.output / kind / identifier
        claim = args.output / "claims" / identifier
        if destination.exists():
            continue
        try:
            claim.symlink_to(options.worker)
        except FileExistsError:
            continue
        try:
            if destination.exists():
                continue
            staging = Path(mkdtemp(prefix=f"{identifier}-", dir=args.output / "attempts"))
            staging.chmod(0o755)
            output = staging / "result"
            print(f"{options.worker} claimed {identifier}", flush=True)
            settings = configure(args, plan, case)
            if backend is None:
                backend = Backend(args.upstream, models, devices, settings.seed,
                                  context_frames=settings.context_frames)
            backend.seed = settings.seed
            if kind == "codec":
                settings.output = output
                run_probe(backend, settings, plan["codec_quantizations"], case_id=identifier)
            else:
                if settings.chunks not in warmed_lengths:
                    warm_backend(backend, settings)
                    warmed_lengths.add(settings.chunks)
                output.mkdir()
                generate_case(case, settings, backend, devices, output, options.worker, ordinal)
            output.rename(destination)
            staging.rmdir()
            print(f"{options.worker} completed {identifier}", flush=True)
        except Exception:
            failed = True
            traceback.print_exc()
            # Release failed jobs so the other worker can retry the paired case.
            if backend is None:
                raise
            for device in set(devices.values()):
                with torch.cuda.device(device):
                    torch.cuda.empty_cache()
        finally:
            claim.unlink()
    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
