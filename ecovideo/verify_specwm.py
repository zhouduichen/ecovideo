"""Compare serial and overlapped SpecWM commits with frozen model weights."""

from copy import copy
import json

from .run import parse_args, run_workflow


def main():
    args = parse_args(require_workflow=False)
    from .backend import Backend

    models = {"large": args.large, "small": args.small, "wan": args.wan}
    devices = {"large": args.large_device, "small": args.small_device, "aux": args.aux_device}
    backend = Backend(args.upstream, models, devices, args.seed, context_frames=args.context_frames)
    args.skip_video = True
    checks = {}
    for route in ("accept", "refine", "reject"):
        logs = []
        for overlap in (False, True):
            settings = copy(args)
            settings.spec_force = route
            settings.spec_overlap = overlap
            outputs = args.output / f"{route}-{'overlap' if overlap else 'serial'}"
            run_workflow(settings, "specwm", backend, devices, outputs)
            logs.append([json.loads(line) for line in (outputs / "chunks.jsonl").read_text().splitlines()])
        serial, overlapped = logs
        if [item["latent_sha256"] for item in serial] != [item["latent_sha256"] for item in overlapped]:
            raise RuntimeError(f"Serial and overlapped commits differ for {route}")
        disposition = "retained" if route == "accept" else "discarded"
        if [item["lookahead"] for item in overlapped] != [disposition] * (args.chunks - 1) + [None]:
            raise RuntimeError(f"Unexpected lookahead disposition for {route}")
        if [item["draft_reused"] for item in overlapped] != [False] + [route == "accept"] * (args.chunks - 1):
            raise RuntimeError(f"Unexpected draft reuse for {route}")
        checks[route] = {"matching_chunks": args.chunks, "lookahead": disposition}
    (args.output / "verification.json").write_text(json.dumps(checks, indent=2) + "\n")


if __name__ == "__main__":
    main()
