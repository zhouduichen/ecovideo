"""Decode each paired evaluation video once and publish ready sample groups."""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import fcntl
import json
from pathlib import Path
import random
import shutil
import sys

import imageio_ffmpeg
import numpy as np
from PIL import Image, ImageDraw

from .run import WORKFLOWS


OUTPUT_WIDTH = 384
FRAME_RATE = 16


def write_json(path, data):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def load_summary(path):
    return json.loads(path.read_text(encoding="utf-8"))


def frame_plan(chunks):
    boundaries = [9 + 12 * index for index in range(chunks - 1)]
    centers = [4] + [boundary + 5 for boundary in boundaries]
    indices = {index for center in centers for index in (center, center + 1)}
    indices.update(index for boundary in boundaries for index in range(boundary - 2, boundary + 2))
    return centers, boundaries, sorted(indices)


def extract_samples(video, expected_frames, indices):
    reader = imageio_ffmpeg.read_frames(
        str(video), pix_fmt="rgb24", input_params=["-threads", "1"],
        output_params=["-vf", f"scale={OUTPUT_WIDTH}:-2", "-threads", "1", "-filter_threads", "1"],
    )
    try:
        width, height = next(reader)["size"]
        selected = set(indices)
        frames = []
        frame_count = 0
        for index, frame in enumerate(reader):
            frame_count = index + 1
            if index in selected:
                pixels = np.frombuffer(frame, dtype=np.uint8).reshape(height, width, 3)
                frames.append(pixels)
    finally:
        reader.close()

    if frame_count != expected_frames or len(frames) != len(indices):
        raise ValueError(f"{video}: expected {expected_frames} frames, decoded {frame_count}")
    return np.stack(frames)


def prepare_case(source, destination):
    ready = destination / "ready.json"
    if ready.is_file():
        return load_summary(ready)

    destination.mkdir(parents=True, exist_ok=True)
    summary = load_summary(source / WORKFLOWS[0] / "summary.json")
    chunk_count = summary["chunks"]
    centers, boundaries, indices = frame_plan(chunk_count)
    expected_frames = 12 * chunk_count - 3
    positions = {index: position for position, index in enumerate(indices)}
    motion = {}

    for mode in WORKFLOWS:
        clip = source / mode
        case_summary = load_summary(clip / "summary.json")
        for field in ("chunks", "frames", "seed", "prompt", "prompt_switch"):
            if case_summary.get(field) != summary.get(field):
                raise ValueError(f"{source.name}: {mode} disagrees on {field}")
        if case_summary["frames"] != expected_frames or case_summary["workflow"] != mode:
            raise ValueError(f"{clip}: unexpected frame layout or workflow")

        output = destination / f"{mode}.npz"
        if output.is_file():
            with np.load(output, allow_pickle=False) as cached:
                if cached["indices"].tolist() != indices:
                    raise ValueError(f"{output}: cached frame indices differ from the evaluation plan")
                motion[mode] = cached["motion_mae"].tolist()
            continue

        frames = extract_samples(clip / "sample.mp4", expected_frames, indices)
        motion[mode] = [
            float(np.abs(frames[positions[center]].astype(np.int16) - frames[positions[center + 1]]).mean() / 255)
            for center in centers
        ]
        temporary = output.with_suffix(".npz.tmp")
        with temporary.open("wb") as file:
            np.savez_compressed(file, frames=frames, indices=np.asarray(indices, dtype=np.int32),
                                motion_mae=np.asarray(motion[mode], dtype=np.float32))
        temporary.replace(output)

    info = {
        "case": source.name, "seed": summary["seed"], "prompt": summary["prompt"],
        "prompt_switch": summary.get("prompt_switch"), "frame_count": expected_frames,
        "centers": centers, "boundaries": boundaries, "workflows": list(WORKFLOWS),
        "motion_pixel_mae_by_chunk": motion,
    }
    write_json(ready, info)
    return info


def blind_groups(ready_cases):
    switched, regular = {}, {}
    for case, info in sorted(ready_cases.items()):
        destination = switched if info["prompt_switch"] else regular
        destination.setdefault(info["prompt"], case)

    preferred = ("prompt-06-", "prompt-02-", "prompt-05-")
    regular_cases = list(regular.values())
    ranked = [case for prefix in preferred for case in regular_cases if case.startswith(prefix)]
    ranked.extend(case for case in regular_cases if case not in ranked)
    return list(switched.values())[:3] + ranked[:3]


def make_contact_sheet(case_dir, modes, centers, destination):
    positions = sorted({0, len(centers) // 3, len(centers) // 2, len(centers) - 1})
    selected = [centers[position] for position in positions]
    tile_width, tile_height = 256, 148
    left, top, gap = 28, 22, 5
    sheet = Image.new("RGB", (left + (tile_width + gap) * len(selected),
                             top + (tile_height + gap) * len(modes)), "#151922")
    labels = ImageDraw.Draw(sheet)
    for column, index in enumerate(selected):
        labels.text((left + column * (tile_width + gap), 5), f"{index / FRAME_RATE:.2f}s", fill="white")
    for row, mode in enumerate(modes):
        y = top + row * (tile_height + gap)
        labels.text((8, y + 5), chr(65 + row), fill="white")
        with np.load(case_dir / f"{mode}.npz", allow_pickle=False) as data:
            frames = data["frames"]
            indices = {int(index): position for position, index in enumerate(data["indices"])}
            for column, index in enumerate(selected):
                image = Image.fromarray(frames[indices[index]])
                image.thumbnail((tile_width, tile_height), Image.Resampling.LANCZOS)
                x = left + column * (tile_width + gap)
                sheet.paste(image, (x, y))
    temporary = destination.with_suffix(".tmp")
    sheet.save(temporary, format="JPEG", quality=90)
    temporary.replace(destination)


def prepare_blind_review(source, output, ready_cases):
    key = {}
    for number, case in enumerate(blind_groups(ready_cases), start=1):
        info = ready_cases[case]
        modes = list(WORKFLOWS)
        random.Random(f"ecovideo-quality-v1:{case}").shuffle(modes)
        label = f"group-{number:02d}"
        folder = output / "blind-review" / label
        folder.mkdir(parents=True, exist_ok=True)
        key[label] = {"case": case, "methods": {chr(65 + index): mode for index, mode in enumerate(modes)}}
        for letter, mode in key[label]["methods"].items():
            video = folder / f"{letter}.mp4"
            if not video.is_file():
                temporary = video.with_suffix(".tmp")
                shutil.copyfile(source / case / mode / "sample.mp4", temporary)
                temporary.replace(video)
        make_contact_sheet(output / "prepared" / case, modes, info["centers"], folder / "contact-sheet.jpg")
        write_json(folder / "prompt.json", {"prompt": info["prompt"], "prompt_switch": info["prompt_switch"]})

    write_json(output / "blind-key.json", key)
    return len(key)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--threads", type=int, default=8)
    args = parser.parse_args()
    if args.threads < 1:
        parser.error("--threads must be positive")

    source = args.source / "evaluation"
    cases = sorted(path for path in source.iterdir() if path.is_dir())
    if not cases:
        raise ValueError(f"No paired evaluation cases in {source}")
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / ".prepare-quality.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit("Quality preparation is already running for this output directory")

        ready_cases, errors = {}, {}

        def prepare(case):
            return prepare_case(case, args.output / "prepared" / case.name)

        def record(case, result):
            try:
                ready_cases[case.name] = result()
                print(f"Prepared {case.name} ({len(ready_cases)}/{len(cases)})", flush=True)
            except Exception as error:
                errors[case.name] = str(error)
                print(f"Preparation failed for {case.name}: {error}", file=sys.stderr, flush=True)

        record(cases[0], lambda: prepare(cases[0]))
        with ThreadPoolExecutor(max_workers=args.threads) as pool:
            futures = {pool.submit(prepare, case): case for case in cases[1:]}
            for future in as_completed(futures):
                record(futures[future], future.result)

        status = {
            "completed_cases": len(ready_cases), "failed_cases": len(errors),
            "videos": len(ready_cases) * len(WORKFLOWS), "cases": sorted(ready_cases), "errors": errors,
        }
        write_json(args.output / "prepared-complete.json", status)
        blind_count = prepare_blind_review(source, args.output, ready_cases)
        print(f"Preparation complete: {status['videos']} videos, {blind_count} blind review groups", flush=True)
        if errors:
            raise SystemExit(1)


if __name__ == "__main__":
    main()
