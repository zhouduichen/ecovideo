"""Score follow-up videos as GPU workers publish complete cases."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic, sleep

import numpy as np

from .followup import jobs, read
from .prepare_quality import extract_samples, frame_plan
from .score_quality import Scorer, publish


def score_clip(path, scorer, temporary, *, summary=None):
    if summary is None:
        summary = read(path / "summary.json")
    chunks = summary["chunks"]
    centers, _, indices = frame_plan(chunks)
    if summary["frames"] != 12 * chunks - 3:
        raise ValueError(f"Unexpected frame layout in {path}")
    frames = extract_samples(path / "sample.mp4", summary["frames"], indices)
    positions = {frame: index for index, frame in enumerate(indices)}
    motion = [float(np.abs(frames[positions[frame]].astype(np.int16) - frames[positions[frame + 1]]).mean() / 255)
              for frame in centers]
    np.savez(temporary, frames=frames, indices=indices, motion_mae=motion)
    return scorer.score(temporary, summary)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for path in ("baseline", "reference-quality", "output", "plan", "clip", "musiq-model", "lpips-backbone"):
        parser.add_argument(f"--{path}", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    args.require_optional = True
    (args.output / "quality").mkdir(parents=True, exist_ok=True)

    scorer = None
    pending = list(jobs(args.baseline, read(args.plan)))
    deadline = monotonic() + 7200
    with TemporaryDirectory(prefix="ecovideo-score-") as work:
        temporary = Path(work) / "samples.npz"
        while pending:
            waiting = []
            for key, identifier, _, modes in pending:
                result = args.output / "quality" / f"{key}.json"
                if result.is_file():
                    continue
                status = args.output / "case-status" / f"{key}.json"
                if not status.is_file():
                    waiting.append((key, identifier, None, modes))
                    continue
                if read(status)["status"] != "complete":
                    raise RuntimeError(f"Generation failed for {key}. See {status}")
                if scorer is None:
                    scorer = Scorer(args)
                source = args.output / "evaluation" / key
                metrics = {label: score_clip(source / label, scorer, temporary) for label, _, _ in modes
                           if label != "specwm-fixed"}
                if key.startswith("spec-"):
                    previous = read(args.reference_quality / "quality" / f"{identifier}.json")
                    if previous["status"] != "complete":
                        raise RuntimeError(f"Original quality result is incomplete for {identifier}")
                    metrics["specwm-fixed"] = previous["videos"]["specwm"]
                publish(result, {"case": identifier, "metrics": metrics})
                print(f"Scored {key}", flush=True)
                deadline = monotonic() + 7200
            pending = waiting
            if pending:
                if monotonic() >= deadline:
                    raise TimeoutError(f"Still waiting for generation of {[key for key, _, _, _ in pending]}")
                sleep(10)


if __name__ == "__main__":
    main()
