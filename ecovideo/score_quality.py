"""Score existing paired videos from the prepared shared frame cache."""

import argparse
import json
import math
from pathlib import Path
from statistics import mean
from time import monotonic, sleep
from unittest.mock import patch

from .job_lock import job_lock
from .run import prompt_switches


WORKFLOWS = ("small-only", "large-only", "bigsmall-fast", "bigsmall", "specwm", "latentduet")


def publish(path, data):
    staging = path.with_suffix(".tmp")
    staging.write_text(json.dumps(data, allow_nan=False, indent=2) + "\n", encoding="utf-8")
    staging.replace(path)


def average(values):
    return mean(values) if values else None


def finite_values(tensor):
    values = tensor.detach().float().cpu().flatten().tolist()
    if not all(math.isfinite(value) for value in values):
        raise ValueError("metric returned a non-finite value")
    return values


def load_musiq(path, device):
    from pyiqa.archs.musiq_arch import MUSIQ

    if not path.is_file():
        raise FileNotFoundError(path)
    return MUSIQ(pretrained="koniq10k", pretrained_model_path=str(path)).eval().to(device)


def load_lpips(path, device):
    import lpips
    import torch
    from torchvision import models

    if not path.is_file():
        raise FileNotFoundError(path)
    backbone = models.squeezenet1_1(weights=None)
    backbone.load_state_dict(torch.load(path, map_location="cpu", weights_only=True), strict=True)
    # LPIPS bundles its calibrated v0.1 projection weights. Supply the verified
    # local trunk to its constructor so it cannot download torchvision weights.
    with patch.object(models, "squeezenet1_1", return_value=backbone):
        metric = lpips.LPIPS(net="squeeze", version="0.1", verbose=False)
    return metric.eval().to(device)


def optional_model(name, loader, path, device, unavailable):
    if path is None:
        unavailable[name] = "checkpoint not provided"
        return None
    try:
        return loader(path, device)
    except Exception as exc:
        unavailable[name] = f"{type(exc).__name__}: {exc}"
        print(f"{name} unavailable: {unavailable[name]}", flush=True)
        return None


class Scorer:
    def __init__(self, args):
        import torch
        from transformers import CLIPModel, CLIPProcessor

        self.device = torch.device(args.device)
        self.processor = CLIPProcessor.from_pretrained(args.clip, local_files_only=True)
        self.clip = CLIPModel.from_pretrained(args.clip, local_files_only=True).eval().to(self.device)
        self.unavailable = {}
        self.require_optional = args.require_optional
        self.musiq = optional_model("musiq", load_musiq, args.musiq_model, self.device, self.unavailable)
        self.lpips = optional_model("lpips", load_lpips, args.lpips_backbone, self.device, self.unavailable)
        if self.require_optional and self.unavailable:
            raise RuntimeError(f"Required quality metrics could not load: {self.unavailable}")
        print(f"Scoring models ready on {self.device}; optional metrics unavailable: {self.unavailable}", flush=True)

    def semantic(self, frames, summary):
        import torch

        switches = prompt_switches(summary.get("prompt_switch"))
        texts = [summary["prompt"], *(event["prompt"] for event in switches)]
        inputs = self.processor(text=texts, images=list(frames), return_tensors="pt", padding=True,
                                truncation=True)
        result = self.clip(**inputs.to(self.device))
        cosine = result.image_embeds.float() @ result.text_embeds.float().T
        indices = torch.arange(len(frames), device=self.device)
        active_text = torch.zeros_like(indices)
        for text_index, event in enumerate(switches, start=1):
            active_text[event["chunk"]:] = text_index
        clip_scores = finite_values(cosine[indices, active_text])
        switch_margin = None
        if switches:
            start = switches[0]["chunk"]
            post = indices[start:]
            active = active_text[start:]
            switch_margin = finite_values(cosine[post, active] - cosine[post, active - 1])
        return clip_scores, switch_margin

    def seam_scores(self, get_frames, switch, boundaries):
        import torch

        def make_input(indices):
            return torch.as_tensor(get_frames(indices), device=self.device).permute(0, 3, 1, 2).float() / 127.5 - 1.0

        left = [index for b in boundaries for index in (b - 1, b - 2, b)]
        right = [index for b in boundaries for index in (b, b - 1, b + 1)]
        distances = finite_values(self.lpips(make_input(left), make_input(right)))
        switch_chunks = {event["chunk"] for event in prompt_switches(switch)}
        records = []
        for index, boundary in enumerate(boundaries, 1):
            seam, before, after = distances[(index - 1) * 3:index * 3]
            adjacent = (before + after) / 2
            records.append({
                "chunk": index,
                "frame": boundary,
                "switch": index in switch_chunks,
                "lpips": seam,
                "adjacent_lpips": adjacent,
                "excess_lpips": seam - adjacent,
            })
        return records

    def score(self, path, summary):
        import numpy as np
        import torch
        from .prepare_quality import frame_plan

        with np.load(path, allow_pickle=False) as bundle:
            frames = bundle["frames"]
            positions = {int(frame): i for i, frame in enumerate(bundle["indices"])}
            motion = bundle["motion_mae"].tolist() if "motion_mae" in bundle else None

        def take(indices):
            return frames[[positions[index] for index in indices]]

        center_indices, boundaries, _ = frame_plan(summary["chunks"])
        centers = take(center_indices)
        unavailable = dict(self.unavailable)
        musiq = seams = None
        with torch.inference_mode():
            clip, switch_margin = self.semantic(centers, summary)
            if self.musiq is not None:
                try:
                    pixels = torch.as_tensor(centers, device=self.device).permute(0, 3, 1, 2).float() / 255.0
                    musiq = [score for batch in pixels.split(2) for score in finite_values(self.musiq(batch))]
                except Exception as exc:
                    unavailable["musiq"] = f"{type(exc).__name__}: {exc}"
            if self.lpips is not None and boundaries:
                try:
                    seams = self.seam_scores(take, summary.get("prompt_switch"), boundaries)
                except Exception as exc:
                    unavailable["lpips"] = f"{type(exc).__name__}: {exc}"
        if self.require_optional and unavailable:
            raise RuntimeError(f"Required quality metrics failed: {unavailable}")

        return {
            "clip_mean": average(clip),
            "clip_by_chunk": clip,
            "clip_switch_new_minus_old": switch_margin,
            "musiq_mean": average(musiq),
            "musiq_by_chunk": musiq,
            "lpips_seam_mean": average([item["lpips"] for item in seams if not item["switch"]]) if seams else None,
            "lpips_seam_excess_mean": average([item["excess_lpips"] for item in seams if not item["switch"]]) if seams else None,
            "lpips_switch_excess": average([item["excess_lpips"] for item in seams if item["switch"]]) if seams else None,
            "lpips_by_boundary": seams,
            "motion_pixel_mae_mean": average(motion),
            "motion_pixel_mae_by_chunk": motion,
            "resolution": list(frames.shape[1:3]),
            "unavailable": unavailable,
        }


def run(args):
    completed = args.output / "quality"
    locks = args.output / "quality-locks"
    completed.mkdir(parents=True, exist_ok=True)
    locks.mkdir(parents=True, exist_ok=True)
    evaluation = args.source / "evaluation"
    cases = sorted(path.name for path in evaluation.iterdir() if path.is_dir())
    if not cases:
        raise RuntimeError("paired run contains no evaluation cases")
    scorer = None
    attempts = 0
    deadline = monotonic() + args.wait_seconds
    while True:
        finished_preparation = (args.output / "prepared-complete.json").is_file()
        for case in cases:
            prepared = args.output / "prepared" / case
            result = completed / f"{case}.json"
            ready = (prepared / "ready.json").is_file()
            if result.is_file() or (not ready and not finished_preparation):
                continue
            with job_lock(locks / case) as acquired:
                if not acquired or result.is_file():
                    continue
                if ready and scorer is None:
                    scorer = Scorer(args)
                record = {"case": case, "worker": args.worker, "status": "failed"}
                try:
                    if not ready:
                        raise RuntimeError("paired frame preparation did not complete")
                    videos = {}
                    for mode in WORKFLOWS:
                        summary_path = evaluation / case / mode / "summary.json"
                        summary = json.loads(summary_path.read_text(encoding="utf-8"))
                        videos[mode] = scorer.score(prepared / f"{mode}.npz", summary)
                    record.update(status="complete", videos=videos)
                except Exception as exc:
                    record["error"] = f"{type(exc).__name__}: {exc}"
                publish(result, record)
            print(f"{args.worker} {case}: {record['status']}", flush=True)
            attempts += 1
            if attempts == 1 and ready and record["status"] != "complete":
                raise RuntimeError(f"first scoring case {case} failed: {record['error']}")
            deadline = monotonic() + args.wait_seconds
            if args.max_cases and attempts >= args.max_cases:
                return

        if all((completed / f"{case}.json").is_file() for case in cases):
            return
        if monotonic() >= deadline:
            raise TimeoutError("timed out waiting for prepared frames or active scoring cases")
        sleep(5)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--worker", required=True)
    parser.add_argument("--clip", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--musiq-model", type=Path)
    parser.add_argument("--lpips-backbone", type=Path)
    parser.add_argument("--require-optional", action="store_true", help="fail the smoke case unless MUSIQ and LPIPS work")
    parser.add_argument("--max-cases", type=int, default=0, help="exit after this many claimed cases; 0 runs the queue")
    parser.add_argument("--wait-seconds", type=int, default=1800)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
