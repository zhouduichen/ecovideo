"""Measure six workflows under the same warmed, paired GPU settings."""

import argparse
from copy import copy
import json
import os
from pathlib import Path
import socket
from time import perf_counter
import traceback

from .batch import publish
from .run import WORKFLOWS, make_workflow, parse_args
from .sampling import generate


CASES = (
    "prompt-02-seed-42",  # Multiple moving objects.
    "prompt-05-seed-42",  # Relatively gentle motion.
    "prompt-06-seed-42",  # Strong motion.
    "prompt-10-seed-42",  # A prompt change during the rollout.
)


def _read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def configure_case(args, source, identifier, thresholds):
    source_case = source / "evaluation" / identifier
    baseline = _read(source_case / "large-only" / "summary.json")
    duet_chunks = [json.loads(line) for line in (source_case / "latentduet" / "chunks.jsonl")
                   .read_text(encoding="utf-8").splitlines()]
    if baseline["chunks"] != 7 or len(duet_chunks) != 7:
        raise ValueError(f"Expected seven chunks in both source runs for {identifier}")

    settings = copy(args)
    settings.seed = baseline["seed"]
    settings.prompt = baseline["prompt"]
    settings.prompt_switch = baseline.get("prompt_switch")
    settings.chunks = baseline["chunks"]
    settings.context_frames = baseline["context_frames"]
    settings.bigsmall_threshold = thresholds["bigsmall_threshold"]
    settings.spec_accept = thresholds["spec_accept"]
    settings.spec_reject = thresholds["spec_reject"]
    settings.spec_force = None
    settings.spec_refine_steps = 1
    settings.duet_quantization = duet_chunks[0]["quantization"]
    settings.duet_drop_chunk = [chunk["chunk"] for chunk in duet_chunks if chunk["route"] == "fallback"]
    return settings


def synchronize(torch, devices):
    for device in devices:
        torch.cuda.synchronize(device)


def warm_backend(backend, settings):
    # Both roles see an opening chunk and a nonempty committed history.
    for role in ("large", "small"):
        history = []
        for index in range(2):
            latent, _ = generate(backend.open(role, index, history, settings.prompt))
            history.append(latent.detach().cpu())
    # The decoder sees the benchmark's full latent shape before measurement.
    backend.decode([history[-1]] * settings.chunks)


def run_timing(settings, mode, backend, devices, torch):
    workflow = make_workflow(settings, mode)
    history = []
    chunk_timings = []
    synchronize(torch, devices)
    for device in devices:
        torch.cuda.reset_peak_memory_stats(device)
    resident = {device: torch.cuda.memory_allocated(device) for device in devices}
    started = perf_counter()
    for index in range(settings.chunks):
        started_chunk = perf_counter()
        prompt = settings.prompt
        if settings.prompt_switch is not None and index >= settings.prompt_switch["chunk"]:
            prompt = settings.prompt_switch["prompt"]
        if workflow is None:
            role = mode.split("-", 1)[0]
            latent, _ = generate(backend.open(role, index, history, prompt))
            metrics = {"route": role, "large_steps": 4 * (role == "large"),
                       "small_steps": 4 * (role == "small")}
        else:
            latent, metrics = workflow.generate_chunk(backend, index, history, prompt)
        committed = latent.detach().cpu()
        if not torch.isfinite(committed).all():
            raise RuntimeError(f"Non-finite latent for {mode} chunk {index}")
        history.append(committed)
        synchronize(torch, devices)
        chunk_timings.append({"chunk": index, "seconds": perf_counter() - started_chunk, **metrics})
    generated = perf_counter()
    pixels = backend.decode(history)
    synchronize(torch, devices)
    decoded = perf_counter()
    frames = pixels.shape[1]
    if frames != 81:
        raise RuntimeError(f"Expected 81 decoded frames for {mode}, got {frames}")
    return {
        "workflow": mode,
        "seed": settings.seed,
        "prompt": settings.prompt,
        "prompt_switch": settings.prompt_switch,
        "chunks": settings.chunks,
        "frames": frames,
        "context_frames": settings.context_frames,
        "first_chunk_latent_seconds": chunk_timings[0]["seconds"],
        "generation_seconds": generated - started,
        "decode_seconds": decoded - generated,
        "generation_and_decode_seconds": decoded - started,
        "device_memory": {
            device: {
                "resident_allocated_mib": round(resident[device] / 2**20, 1),
                "peak_allocated_mib": round(torch.cuda.max_memory_allocated(device) / 2**20, 1),
                "peak_reserved_mib": round(torch.cuda.max_memory_reserved(device) / 2**20, 1),
            } for device in devices
        },
        "chunk_timings": chunk_timings,
    }


def main():
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--worker", required=True)
    parser.add_argument("--host", default=os.environ.get("ECOVIDEO_HOST", socket.gethostname()))
    parser.add_argument("--gpu-pair", default=os.environ.get("ECOVIDEO_GPU_PAIR"))
    options, remaining = parser.parse_known_args()
    args = parse_args(remaining, require_workflow=False)

    import torch
    from .backend import Backend

    thresholds = _read(options.source / "thresholds.json")
    cases = [configure_case(args, options.source, identifier, thresholds) for identifier in CASES]
    if len({case.context_frames for case in cases}) != 1:
        raise ValueError("A timing worker requires one context-window configuration")
    claims = args.output / "timing-claims"
    statuses = args.output / "timing-status"
    timings = args.output / "timing"
    for directory in (claims, statuses, timings):
        directory.mkdir(parents=True, exist_ok=True)

    models = {"large": args.large, "small": args.small, "wan": args.wan}
    roles = {"large": args.large_device, "small": args.small_device, "aux": args.aux_device}
    devices = sorted(set(roles.values()))
    metadata = {"worker": options.worker, "host": options.host, "gpu_pair": options.gpu_pair,
                "device_roles": roles, "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
                "nvidia_visible_devices": os.environ.get("NVIDIA_VISIBLE_DEVICES")}
    for device in devices:
        torch.zeros(1, device=device, dtype=torch.bfloat16).cpu()
    backend = None
    failed = False
    print(f"Timing worker ready: {json.dumps(metadata)}", flush=True)

    with torch.inference_mode():
        for index, (identifier, settings) in enumerate(zip(CASES, cases)):
            claim = claims / identifier
            try:
                claim.symlink_to(options.worker)
            except FileExistsError:
                continue
            path = timings / identifier
            status_path = statuses / f"{identifier}.json"
            order = WORKFLOWS[index:] + WORKFLOWS[:index]
            try:
                path.mkdir(exist_ok=True)
                print(f"{options.worker} claimed {identifier}", flush=True)
                if backend is None:
                    backend = Backend(args.upstream, models, roles, settings.seed,
                                      context_frames=settings.context_frames)
                    warm_backend(backend, settings)
                    synchronize(torch, devices)
                backend.seed = settings.seed
                started = perf_counter()
                backend._encode(settings.prompt)
                if settings.prompt_switch is not None:
                    backend._encode(settings.prompt_switch["prompt"])
                synchronize(torch, devices)
                prepare_seconds = perf_counter() - started
                for ordinal, mode in enumerate(order, start=1):
                    row = run_timing(settings, mode, backend, devices, torch)
                    row.update(metadata, case=identifier, order=ordinal, preencode_seconds=prepare_seconds)
                    publish(path / f"{mode}.json", row)
                    print(f"{identifier} {mode} {row['generation_seconds']:.1f}s generated, "
                          f"{row['decode_seconds']:.1f}s decoded", flush=True)
            except Exception as error:
                failed = True
                publish(status_path, {**metadata, "status": "failed", "error": str(error)})
                traceback.print_exc()
            else:
                publish(status_path, {**metadata, "status": "complete", "order": order})
    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
