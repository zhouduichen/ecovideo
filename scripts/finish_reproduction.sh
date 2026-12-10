#!/usr/bin/env bash
set -euo pipefail

run=$1
assets=$2
cd "$run/source"
exec 9>"$run/workers/score.lock"
flock -n 9
status="$run/workers/finalize.exit"
rm -f "$status"

export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=6 MKL_NUM_THREADS=6
python=/data/ecovideo/venv/bin/python
"$python" -u -m ecovideo.score_reproduction --plan "$run/plan.json" --output "$run" \
    --device cpu --clip /data/models/clip-vit-large-patch14-336 --wait-seconds 28800 \
    --musiq-model "$assets/musiq_koniq_ckpt-e95806b9.pth" \
    --lpips-backbone "$assets/squeezenet1_1-b8a52dc0.pth" --require-optional &
scorer=$!
record_exit() {
    if [ -n "$scorer" ]; then kill "$scorer" 2>/dev/null || true; fi
    printf '%s\n' "$1" >"$status.tmp"
    mv "$status.tmp" "$status"
}
trap 'record_exit "$?"' EXIT

render_report() {
    if [ -f "$run/render_feishu.py" ] && [ -f "$run/prompt-switch-clip.json" ]; then
        python3 "$run/render_feishu.py" --run "$run" --output "$run/feishu-evidence.md"
    fi
}

last=
while true; do
    counts=$(
        for directory in "$run/cases" "$run/codec" "$run/scores"; do
            if [ -d "$directory" ]; then
                find "$directory" -mindepth 1 -maxdepth 1 ! -name '*.tmp' -printf '%h\n'
            fi
        done | sort | uniq -c
    )
    if [ "$counts" != "$last" ] || [ ! -f "$run/reproduction-results.json" ]; then
        python3 -m ecovideo.report_reproduction --run "$run" --plan "$run/plan.json" --allow-partial
        render_report
        last=$counts
    fi
    if [ -n "$scorer" ] && ! kill -0 "$scorer" 2>/dev/null; then
        result=0
        wait "$scorer" || result=$?
        scorer=
        if [ "$result" -ne 0 ]; then exit "$result"; fi
        codec_deadline=$((SECONDS + 28800))
    fi
    if [ -z "$scorer" ]; then
        if { [ -s "$run/workers/generate-native.exit" ] && [ -s "$run/workers/generate-driver.exit" ]; } ||
            [ "$SECONDS" -ge "$codec_deadline" ] || python3 - "$run" <<'PY'
import json
from pathlib import Path
import sys

root = Path(sys.argv[1])
plan = json.loads((root / "plan.json").read_text())
sys.exit(0 if all((root / "codec" / case["id"] / "summary.json").is_file()
                  for case in plan["codec_cases"]) else 1)
PY
        then
            python3 -m ecovideo.report_reproduction --run "$run" --plan "$run/plan.json"
            render_report
            exit 0
        fi
    fi
    sleep 30
done
