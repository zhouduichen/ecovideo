"""Score complete reproduction videos with the shared CLIP, MUSIQ and LPIPS evaluator."""

import argparse
import fcntl
from os import getpid
from pathlib import Path
from socket import gethostname
import sys
from tempfile import TemporaryDirectory
from time import monotonic, sleep

from .prepare_quality import load_summary
from .reproduction import MODELS
from .score_followup import score_clip
from .score_quality import Scorer, publish


def score_case(source, case, scorer, samples):
    summaries = {}
    for mode in case["modes"]:
        folder = source / mode
        summary = load_summary(folder / "summary.json")
        for field in ("prompt", "seed", "chunks", "prompt_switch"):
            if summary[field] != case[field]:
                raise ValueError(f"Saved {field} disagrees with the plan for {folder}")
        if summary["workflow"] != MODELS[mode]:
            raise ValueError(f"Saved workflow disagrees with the plan for {folder}")
        summaries[mode] = summary
    if len({summary["context_frames"] for summary in summaries.values()}) != 1:
        raise ValueError(f"Context window differs across workflows in {source}")

    clip_text = case["prompt"]
    if case["suite"] == "vbench":
        clip_text = case.get("original_prompt") or clip_text
    return {
        mode: {**score_clip(source / mode, scorer, samples, summary={**summary, "prompt": clip_text}),
               "clip_text": clip_text}
        for mode, summary in summaries.items()
    }


def run(args):
    cases = load_summary(args.plan)["cases"]
    pending = {case["id"]: case for case in cases}
    if not pending or len(pending) != len(cases):
        raise ValueError("The reproduction plan must contain unique case IDs")

    scores = args.output / "scores"
    claims = args.output / "score-claims"
    scores.mkdir(parents=True, exist_ok=True)
    claims.mkdir(parents=True, exist_ok=True)
    scorer = None
    failed = []
    attempts = 0
    deadline = monotonic() + args.wait_seconds
    with TemporaryDirectory(prefix="ecovideo-reproduction-score-") as work:
        samples = Path(work) / "samples.npz"
        while pending:
            for identifier, case in list(pending.items()):
                result = scores / f"{identifier}.json"
                if result.is_file():
                    del pending[identifier]
                    continue
                source = args.output / "cases" / identifier
                manifest = source / "case.json"
                if not manifest.is_file():
                    continue

                # Keep the inode in place so every worker locks the same file.
                with (claims / identifier).open("a") as claim:
                    try:
                        fcntl.flock(claim, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    except BlockingIOError:
                        continue
                    if result.is_file():
                        del pending[identifier]
                        continue
                    if scorer is None:
                        scorer = Scorer(args)
                    try:
                        ready = load_summary(manifest)
                        if ready["case"] != identifier or sorted(ready["order"]) != sorted(case["modes"]):
                            raise ValueError(f"Manifest disagrees with the plan for {identifier}")
                        publish(result, score_case(source, case, scorer, samples))
                    except Exception as exc:
                        failed.append(identifier)
                        print(f"{args.worker} could not score {identifier}: {type(exc).__name__}: {exc}",
                              file=sys.stderr, flush=True)
                    else:
                        print(f"{args.worker} scored {identifier}", flush=True)
                    del pending[identifier]
                    attempts += 1
                    deadline = monotonic() + args.wait_seconds
                    if args.max_cases and attempts >= args.max_cases:
                        break

            if not pending or args.wait_seconds == 0 or (args.max_cases and attempts >= args.max_cases):
                break
            remaining = deadline - monotonic()
            if remaining <= 0:
                raise TimeoutError(f"Still waiting for scoreable cases: {', '.join(pending)}")
            sleep(min(5, remaining))
    if failed:
        raise RuntimeError(f"Scoring failed for retryable cases: {', '.join(failed)}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for path in ("plan", "output", "clip"):
        parser.add_argument(f"--{path}", type=Path, required=True)
    parser.add_argument("--musiq-model", type=Path)
    parser.add_argument("--lpips-backbone", type=Path)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--worker", default=f"{gethostname()}-{getpid()}")
    parser.add_argument("--require-optional", action="store_true", help="Require MUSIQ and LPIPS to score successfully.")
    parser.add_argument("--max-cases", type=int, default=0, help="Maximum attempted cases. Zero runs the queue.")
    parser.add_argument("--wait-seconds", type=int, default=7200, help="Wait for queued cases. Zero scans once.")
    args = parser.parse_args(argv)
    if args.max_cases < 0 or args.wait_seconds < 0:
        parser.error("--max-cases and --wait-seconds must be nonnegative")
    run(args)


if __name__ == "__main__":
    main()
