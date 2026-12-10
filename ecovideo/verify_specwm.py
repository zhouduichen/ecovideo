"""Compare serial and overlapped SpecWM commits with frozen model weights."""

from copy import copy
import json

from .run import parse_args, run_workflow


def verify_lookahead(rows):
    previous_lookahead = None
    for index, row in enumerate(rows):
        reused = previous_lookahead == "retained"
        if row.get("draft_reused", False) is not reused:
            raise RuntimeError(f"Unexpected draft reuse at chunk {index}")
        route = row["route"]
        lookahead = None
        if index + 1 < len(rows) and route != "target-only":
            lookahead = "retained" if route == "accept" else "discarded"
        if row.get("lookahead") != lookahead:
            raise RuntimeError(f"Unexpected lookahead disposition at chunk {index}")
        previous_lookahead = lookahead


def verify_commits(args, serial, overlapped):
    if len(serial) != args.chunks or len(overlapped) != args.chunks:
        raise RuntimeError("Both runs must commit every chunk")
    committed_fields = ("chunk", "latent_sha256", "route", "refine_steps", "large_steps")
    transition = 0
    for index, (reference, actual) in enumerate(zip(serial, overlapped)):
        if any(reference[key] != actual[key] for key in committed_fields):
            raise RuntimeError(f"Serial and overlapped commits differ at chunk {index}")
        route = actual["route"]
        if actual["chunk"] != index:
            raise RuntimeError(f"Unexpected commit index at chunk {index}")
        if args.spec_force is not None and route != args.spec_force:
            raise RuntimeError(f"Expected forced route {args.spec_force} at chunk {index}")
        switch = args.prompt_switch
        if switch is not None and index == switch["chunk"] and switch["prompt"] != args.prompt:
            transition = index
        refinement = 0
        if route == "refine":
            refinement = max(1, 3 - (index - transition)) if args.spec_transition_refinement else args.spec_refine_steps
        budgets = {"accept": 1, "refine": 1 if refinement == 1 else 1 + refinement, "reject": 5, "target-only": 4}
        if (actual["refine_steps"], actual["large_steps"]) != (refinement, budgets[route]):
            raise RuntimeError(f"Unexpected target denoising budget at chunk {index}")
    verify_lookahead(overlapped)
    return {
        "matching_chunks": args.chunks,
        "routes": [row["route"] for row in overlapped],
        "refine_steps": [row["refine_steps"] for row in overlapped],
        "target_steps": [row["large_steps"] for row in overlapped],
    }


def main():
    args = parse_args(require_workflow=False)
    from .backend import Backend

    models = {"large": args.large, "small": args.small, "wan": args.wan}
    devices = {"large": args.large_device, "small": args.small_device, "aux": args.aux_device}
    backend = Backend(args.upstream, models, devices, args.seed, context_frames=args.context_frames)
    args.skip_video = True
    checks = {}
    if args.spec_force is not None:
        routes = (args.spec_force,)
    elif args.spec_transition_refinement:
        routes = (None, "refine")
    else:
        routes = ("accept", "refine", "reject")
    for route in routes:
        logs = []
        label = route or "automatic"
        for overlap in (False, True):
            settings = copy(args)
            settings.spec_force = route
            settings.spec_overlap = overlap
            outputs = args.output / f"{label}-{'overlap' if overlap else 'serial'}"
            run_workflow(settings, "specwm", backend, devices, outputs)
            logs.append([json.loads(line) for line in (outputs / "chunks.jsonl").read_text().splitlines()])
        checks[label] = verify_commits(settings, *logs)
    (args.output / "verification.json").write_text(json.dumps(checks, indent=2) + "\n")


if __name__ == "__main__":
    main()
