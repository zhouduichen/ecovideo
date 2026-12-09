"""Compare LatentDuet correction and full-latent codec payloads on a fixed history."""

import argparse
import json
import math

import torch

from .batch import publish
from .duet_stream import generate_role, reconstruct
from .latentduet import decode_residual, encode_residual
from .run import parse_args, prompt_for_chunk


def measure(payload, reconstructed, target):
    error = reconstructed.double() - target.double()
    return {
        "payload_bytes": len(payload),
        "latent_mae": error.abs().mean().item(),
        "latent_rmse": error.square().mean().sqrt().item(),
    }


def compare_codecs(replica, target, quantization):
    dtype = torch.float64 if quantization == 0 else torch.float32
    residual_payload = encode_residual(target.to(dtype) - replica.to(dtype), quantization)
    full_payload = encode_residual(target.to(dtype), quantization)
    corrected = reconstruct(replica, residual_payload, quantization)
    decoded_full = decode_residual(full_payload, target.shape, quantization).to(target.dtype)
    return {
        "quantization": quantization,
        "residual": measure(residual_payload, corrected, target),
        "full": measure(full_payload, decoded_full, target),
    }


def summarize_quantization(rows, q_index, quantization, latent_values):
    result = {"quantization": quantization}
    for variant in ("residual", "full"):
        metrics = [row["quantization_results"][q_index][variant] for row in rows]
        weights = [row["latent_values"] for row in rows]
        result[variant] = {
            "payload_bytes": sum(metric["payload_bytes"] for metric in metrics),
            "latent_mae": sum(weight * metric["latent_mae"] for weight, metric in zip(weights, metrics)) / latent_values,
            "latent_rmse": math.sqrt(
                sum(weight * metric["latent_rmse"] ** 2 for weight, metric in zip(weights, metrics)) / latent_values
            ),
        }
    result["residual_byte_saving"] = 1 - result["residual"]["payload_bytes"] / result["full"]["payload_bytes"]
    return result


@torch.inference_mode()
def run_probe(backend, args, quantizations, *, case_id=None):
    args.output.mkdir(parents=True, exist_ok=False)
    rows, history = [], []
    with (args.output / "chunks.jsonl").open("w", encoding="utf-8", buffering=1) as output:
        for index in range(args.chunks):
            prompt = prompt_for_chunk(args.prompt, args.prompt_switch, index)
            replica = generate_role(backend, "small", index, history, prompt)
            target = generate_role(backend, "large", index, history, prompt)
            if replica.shape != target.shape or replica.dtype != target.dtype:
                raise ValueError(f"Replica and target latent formats differ at chunk {index}")
            row = {
                "chunk": index,
                "case_id": case_id,
                "seed": args.seed,
                "prompt": prompt,
                "latent_values": target.numel(),
                "quantization_results": [compare_codecs(replica, target, q) for q in quantizations],
            }
            history.append(target)
            rows.append(row)
            output.write(json.dumps(row, ensure_ascii=False) + "\n")
            print(json.dumps({"event": "chunk", **row}, ensure_ascii=False), flush=True)

    latent_values = sum(row["latent_values"] for row in rows)
    summary = {
        "case_id": case_id,
        "seed": args.seed,
        "prompt": args.prompt,
        "prompt_switch": args.prompt_switch,
        "chunks": len(rows),
        "context_frames": args.context_frames,
        "history_policy": "full_14b_clean",
        "byte_scope": "codec_payload",
        "latent_values": latent_values,
        "quantization_results": [
            summarize_quantization(rows, q_index, q, latent_values) for q_index, q in enumerate(quantizations)
        ],
    }
    publish(args.output / "summary.json", summary)
    print(json.dumps({"event": "summary", **summary}, ensure_ascii=False), flush=True)
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__, add_help=False, allow_abbrev=False,
        epilog="Also accepts the shared model, device, context, prompt, seed, chunk and output arguments.",
    )
    parser.add_argument("--quantization", type=float, action="append", metavar="STEP",
                        help="Quantization step, repeat to compare multiple steps and use 0 for unquantized payloads.")
    parser.add_argument("--case-id", help="Identifier included in JSON output.")
    options, remaining = parser.parse_known_args(argv)
    if "--help" in remaining or "-h" in remaining:
        parser.print_help()
    args = parse_args(remaining, require_workflow=False)
    if args.workflow:
        parser.error("The codec probe uses its own fixed history. Omit --workflow.")
    quantizations = options.quantization
    if not quantizations or any(not math.isfinite(q) or q < 0 for q in quantizations):
        parser.error("Specify at least one finite nonnegative --quantization step.")
    if len(quantizations) != len(set(quantizations)):
        parser.error("Specify each quantization step once.")

    from .backend import Backend

    models = {"large": args.large, "small": args.small, "wan": args.wan}
    devices = {"large": args.large_device, "small": args.small_device, "aux": args.aux_device}
    backend = Backend(args.upstream, models, devices, args.seed, context_frames=args.context_frames)
    run_probe(backend, args, quantizations, case_id=options.case_id)


if __name__ == "__main__":
    main()
