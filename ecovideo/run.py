import argparse
from contextlib import closing, nullcontext
import hashlib
import json
from pathlib import Path
from time import perf_counter

from .sampling import generate


WORKFLOWS = ("small-only", "large-only", "bigsmall-fast", "bigsmall", "specwm", "latentduet")
DEFAULT_PROMPT = (
    "A black and white border collie runs along a shallow stream in an autumn "
    "forest, splashing water as the camera tracks smoothly alongside it."
)


def parse_args(argv=None, *, require_workflow=True):
    parser = argparse.ArgumentParser(description="Run a chunked video model workflow.")
    parser.add_argument("--workflow", choices=WORKFLOWS, action="append", default=[], required=require_workflow)
    parser.add_argument("--upstream", type=Path, required=True)
    parser.add_argument("--large", type=Path, required=True)
    parser.add_argument("--small", type=Path, required=True)
    parser.add_argument("--wan", type=Path, required=True)
    parser.add_argument("--large-device", default="cuda:0")
    parser.add_argument("--small-device", default="cuda:1")
    parser.add_argument("--aux-device", default="cuda:2")
    parser.add_argument("--context-frames", type=int, default=3)
    parser.add_argument("--prompt", default=DEFAULT_PROMPT)
    parser.add_argument("--prompt-switch", nargs=2, metavar=("CHUNK", "PROMPT"),
                        help="Change the prompt at this zero-based chunk index.")
    parser.add_argument("--chunks", type=int, default=3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--bigsmall-threshold", type=float, default=0.35)
    parser.add_argument("--spec-accept", type=float)
    parser.add_argument("--spec-reject", type=float)
    refinement = parser.add_mutually_exclusive_group()
    refinement.add_argument("--spec-refine-steps", type=int, choices=(1, 2, 3), default=1)
    refinement.add_argument("--spec-transition-refinement", action="store_true",
                            help="Schedule 3, 2, 1 refinement steps after a prompt change.")
    parser.add_argument("--spec-force", choices=("accept", "refine", "reject", "target-only"))
    parser.add_argument("--spec-overlap", action="store_true")
    parser.add_argument("--duet-quantization", type=float, default=0.0)
    parser.add_argument("--duet-drop-chunk", type=int, action="append", default=[])
    parser.add_argument("--skip-video", action="store_true")
    args = parser.parse_args(argv)
    if args.chunks < 1 or args.context_frames < 0:
        parser.error("Use at least one chunk and a non-negative context length.")
    if args.prompt_switch is not None:
        chunk, prompt = args.prompt_switch
        try:
            chunk = int(chunk)
        except ValueError:
            parser.error("The prompt switch chunk must be an integer.")
        if not 1 <= chunk < args.chunks:
            parser.error("The prompt switch chunk must follow the first and precede the end.")
        args.prompt_switch = {"chunk": chunk, "prompt": prompt}
    if len(set(args.workflow)) != len(args.workflow):
        parser.error("Each workflow can be selected only once per invocation.")
    return args


def make_workflow(args, mode):
    if mode in ("bigsmall", "bigsmall-fast"):
        from .bigsmall import BigSmall

        return BigSmall(fast=mode == "bigsmall-fast", threshold=args.bigsmall_threshold,
                        plan_at=getattr(args, "plan_at", 0))
    if mode == "specwm":
        from .specwm import SpecWM

        thresholds = {}
        if args.spec_accept is not None:
            thresholds["threshold"] = args.spec_accept
        if args.spec_reject is not None:
            thresholds["reject_threshold"] = args.spec_reject
        return SpecWM(refine_steps=args.spec_refine_steps, forced=args.spec_force,
                      adaptive_refinement=args.spec_transition_refinement, overlap=args.spec_overlap, **thresholds)
    if mode == "latentduet":
        from .latentduet import LatentDuet

        return LatentDuet(quantization=args.duet_quantization, drop_chunks=args.duet_drop_chunk)
    return None


def prompt_switches(switch):
    if isinstance(switch, dict):
        return (switch,)
    return switch or ()


def prompt_for_chunk(prompt, switch, index):
    for event in prompt_switches(switch):
        if index < event["chunk"]:
            break
        prompt = event["prompt"]
    return prompt


def generate_chunk(args, mode, workflow, backend, index, history):
    switch = getattr(args, "prompt_switch", None)
    prompt = prompt_for_chunk(args.prompt, switch, index)
    if workflow is None:
        role = mode.split("-", 1)[0]
        latent, _ = generate(backend.open(role, index, history, prompt))
        return latent, {"route": role, "large_steps": 4 * (role == "large"), "small_steps": 4 * (role == "small")}
    if mode == "specwm" and args.spec_overlap and index + 1 < args.chunks:
        next_prompt = prompt_for_chunk(args.prompt, switch, index + 1)
        return workflow.generate_chunk(backend, index, history, prompt, next_prompt=next_prompt)
    return workflow.generate_chunk(backend, index, history, prompt)


def write_video(path, pixels):
    import imageio_ffmpeg
    import torch

    frames = (pixels[0].clamp(0, 1) * 255).round().to(torch.uint8).permute(0, 2, 3, 1).contiguous()
    _, height, width, _ = frames.shape
    writer = imageio_ffmpeg.write_frames(
        str(path), (width, height), fps=16, codec="libx264", pix_fmt_out="yuv420p", macro_block_size=1,
    )
    writer.send(None)
    try:
        for frame in frames.numpy():
            writer.send(frame.tobytes())
    finally:
        writer.close()
    return len(frames)


def run_workflow(args, mode, backend, devices, outputs):
    import torch

    outputs.mkdir(parents=True, exist_ok=False)
    for device in set(devices.values()):
        if torch.cuda.memory_reserved(device):
            torch.cuda.reset_peak_memory_stats(device)
    workflow = make_workflow(args, mode)
    history = []
    started = perf_counter()
    prompt_switch = getattr(args, "prompt_switch", None)
    collect_changes = getattr(args, "collect_changes", False)
    if collect_changes:
        from .bigsmall import change_score

    lifecycle = closing(workflow) if mode == "specwm" else nullcontext()
    with lifecycle, (outputs / "chunks.jsonl").open("w", encoding="utf-8") as chunk_log:
        for index in range(args.chunks):
            chunk_started = perf_counter()
            latent, metrics = generate_chunk(args, mode, workflow, backend, index, history)
            if collect_changes and index >= 2:
                metrics["calibration_change_score"] = change_score(history[-2], history[-1])
            committed = latent.detach().cpu()
            if not torch.isfinite(committed).all():
                raise RuntimeError(f"Non-finite latent in chunk {index}")
            if mode == "specwm":
                metrics["latent_sha256"] = hashlib.sha256(committed.contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()
            history.append(committed)
            row = {"chunk": index, "seconds": perf_counter() - chunk_started, **metrics}
            encoded = json.dumps(row, ensure_ascii=False)
            print(encoded, flush=True)
            chunk_log.write(encoded + "\n")
            chunk_log.flush()

    generation = perf_counter() - started
    pixels = None if args.skip_video else backend.decode(history)
    generated_and_decoded = perf_counter() - started
    frames = None if pixels is None else write_video(outputs / "sample.mp4", pixels)
    result = {
        "workflow": mode, "seed": args.seed, "prompt": args.prompt,
        "prompt_switch": prompt_switch,
        "chunks": args.chunks, "frames": frames, "context_frames": args.context_frames,
        "generation_seconds": generation, "wall_seconds": perf_counter() - started,
        "decode_seconds": None if pixels is None else generated_and_decoded - generation,
        "generation_and_decode_seconds": None if pixels is None else generated_and_decoded,
        "peak_reserved_mib": {
            name: round(torch.cuda.max_memory_reserved(device) / 2**20, 1)
            for name, device in devices.items()
        },
    }
    if mode == "specwm":
        result["spec_refinement"] = "transition" if args.spec_transition_refinement else args.spec_refine_steps
        result["spec_overlap"] = args.spec_overlap
    if getattr(args, "plan_at", 0):
        result["plan_at"] = args.plan_at
    (outputs / "summary.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False), flush=True)


def main():
    args = parse_args()
    from .backend import Backend

    models = {"large": args.large, "small": args.small, "wan": args.wan}
    devices = {"large": args.large_device, "small": args.small_device, "aux": args.aux_device}
    backend = Backend(args.upstream, models, devices, args.seed, context_frames=args.context_frames)
    for mode in args.workflow:
        output = args.output if len(args.workflow) == 1 else args.output / mode
        run_workflow(args, mode, backend, devices, output)


if __name__ == "__main__":
    main()
