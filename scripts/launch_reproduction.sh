#!/usr/bin/env bash
set -euo pipefail

run=$1
kind=$2
relative=${run#/data/ecovideo/}
cd "$run/source"
source scripts/gpu_pair.sh
exec 9>"$run/workers/generate-$kind.lock"
flock -n 9
status="$run/workers/generate-$kind.exit"
rm -f "$status"
record_exit() {
    printf '%s\n' "$1" >"$status.tmp"
    mv "$status.tmp" "$status"
}
trap 'record_exit "$?"' EXIT

waiting() {
    python3 - "$run" <<'PY'
import json
from pathlib import Path
import sys

root = Path(sys.argv[1])
plan = json.loads((root / "plan.json").read_text())
print("yes" if any(
    not (root / folder / case["id"]).is_dir()
    for folder, cases in (("cases", plan["cases"]), ("codec", plan["codec_cases"]))
    for case in cases
) else "no")
PY
}

printf '%s waiting for a free pair on %s\n' "$(date -Is)" "$(hostname)"
while true; do
    pending=$(waiting)
    if [ "$pending" = no ]; then break; fi
    if [ "$kind" = native ]; then
        if ! gpus=$(pair) || [ -z "$gpus" ]; then sleep 20; continue; fi
        deps=$(cat /data/ecovideo/logs/local-deps.path)
        gpu_args=(--gpus "\"device=$gpus\"")
    else
        if ! idle=$(python3 scripts/cuda_resources.py); then sleep 20; continue; fi
        mapfile -t cards < <(awk 'NF >= 3' <<<"$idle" | head -2)
        if [ "${#cards[@]}" -lt 2 ]; then sleep 20; continue; fi
        read -r _ first_minor first_uuid <<<"${cards[0]}"
        read -r _ second_minor second_uuid <<<"${cards[1]}"
        gpus="$first_uuid,$second_uuid"
        deps=/data/ecovideo/docker-deps
        gpu_args=(--device /dev/nvidiactl --device /dev/nvidia-uvm
            --device "/dev/nvidia$first_minor" --device "/dev/nvidia$second_minor"
            -e LD_LIBRARY_PATH=/driver:/usr/local/cuda/lib64 -e "CUDA_VISIBLE_DEVICES=$gpus")
        for library in libcuda.so.1 libnvidia-ptxjitcompiler.so.1 libnvidia-nvvm.so.4; do
            path=$(/sbin/ldconfig -p | awk -v lib="$library" '$1 == lib && !p {p=$NF} END {print p}')
            if [ -n "$path" ]; then gpu_args+=(-v "$(readlink -f "$path"):/driver/$library:ro"); fi
        done
    fi

    worker="$(hostname)/$gpus"
    printf '%s starting the matched batch on %s\n' "$(date -Is)" "$worker"
    docker run --rm --name "ecovideo-reproduction-$kind" --user "$(id -u):$(id -g)" \
        "${gpu_args[@]}" --network none \
        -e HOME=/tmp -e DISABLE_SAGEATTENTION=1 -e HF_HUB_OFFLINE=1 -e TRANSFORMERS_OFFLINE=1 \
        -e OMP_NUM_THREADS=8 -e MKL_NUM_THREADS=8 -e "PYTHONPATH=/project/$relative/source:/deps" \
        -v /data/ecovideo:/project -v /data/models:/data/models:ro -v "$deps:/deps:ro" \
        -w "/project/$relative/source" pytorch/pytorch:2.4.0-cuda12.4-cudnn9-devel \
        python -u -m ecovideo.reproduction --worker "$worker" --plan "/project/$relative/plan.json" \
        --output "/project/$relative" --upstream /project/upstream \
        --large /data/models/Krea-Realtime-14B/krea-realtime-video-14b.safetensors \
        --small /data/models/Self-Forcing/checkpoints/self_forcing_dmd.pt --wan /data/models/Wan2.1-T2V-1.3B \
        --large-device cuda:0 --small-device cuda:1 --aux-device cuda:1 9>&-
    exit 0
done
