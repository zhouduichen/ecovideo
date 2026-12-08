"""Check the committed history and fault dispositions at both LatentDuet endpoints."""

import argparse
import json
from pathlib import Path


def read_log(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()
            if line.startswith("{")]


def verify_logs(edge, cloud):
    expected = ["corrected", "fallback", "fallback", "corrected"]
    edge_commits = [row for row in edge if "route" in row]
    cloud_commits = [row for row in cloud if "route" in row]
    if len(edge_commits) != len(expected) or len(cloud_commits) != len(expected):
        raise ValueError("Expected exactly four commits at each endpoint")
    for index, (edge_row, cloud_row, route) in enumerate(zip(edge_commits, cloud_commits, expected)):
        if edge_row["chunk"] != index or cloud_row["chunk"] != index:
            raise ValueError(f"Unexpected commit position at chunk {index}")
        if edge_row["route"] != route or cloud_row["route"] != route:
            raise ValueError(f"Unexpected route at chunk {index}")
        if edge_row["history"] != cloud_row["history"] or not cloud_row["verified"]:
            raise ValueError(f"History mismatch at chunk {index}")
        if (edge_row["received_bytes"] > 0) != (route == "corrected"):
            raise ValueError(f"Unexpected received correction bytes at chunk {index}")

    if not any(row.get("event") == "discarded" and row["chunk"] == 1 for row in edge):
        raise ValueError("The delayed correction was not recorded as discarded")
    if cloud_commits[1]["payload_bytes"] <= 0 or cloud_commits[2]["payload_bytes"] != 0:
        raise ValueError("Expected one delayed correction and one deliberately dropped correction")
    final_history = edge_commits[-1]["history"]
    if not any(row.get("event") == "shared_history_verified" and row["history"] == final_history
               and row["chunks"] == len(expected) for row in edge):
        raise ValueError("Missing confirmation of the final shared history")
    return {"matching_commits": len(expected), "routes": expected, "history": final_history}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--transport-preflight", action="store_true")
    args = parser.parse_args()
    if args.transport_preflight:
        edge_path = args.run / "workers/tcp-preflight-edge.log"
        cloud_path = args.run / "workers/tcp-preflight-cloud.log"
    else:
        edge_path = args.run / "duet-edge/stream.jsonl"
        cloud_path = args.run / "duet-cloud/stream.jsonl"
        for marker in ("edge-exit", "cloud-exit"):
            if (args.run / marker).read_text().strip() != "0":
                raise ValueError(f"Endpoint status in {marker} is not successful")
    edge = read_log(edge_path)
    result = verify_logs(edge, read_log(cloud_path))
    result["profile"] = "test-backend TCP" if args.transport_preflight else "frozen-model TCP"
    if not args.transport_preflight:
        from imageio_ffmpeg import count_frames_and_secs

        frames, _ = count_frames_and_secs(str(args.run / "duet-edge/sample.mp4"))
        if frames != 45 or not any(row.get("event") == "video_written" and row["frames"] == 45 for row in edge):
            raise ValueError(f"Expected a 45-frame edge video, got {frames}")
        result["frames"] = frames
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
