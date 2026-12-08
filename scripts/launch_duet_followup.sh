#!/usr/bin/env bash
set -eu

run=$1
baseline=$2
role=$3
address=$4
relative=${run#/data/ecovideo/}
cd "$run/source"
source scripts/gpu_pair.sh
exec 9>"$run/workers/.duet-$role.lock"
flock -n 9

values=$(python3 - "$baseline" <<'PY'
import json
from pathlib import Path
import sys

settings = json.loads(Path("benchmarks/followup.json").read_text())["latentduet"]
case = Path(sys.argv[1]) / "evaluation" / settings["case"] / "large-only" / "summary.json"
summary = json.loads(case.read_text())
print(summary["prompt"], summary["seed"], summary["context_frames"], settings["chunks"],
      settings["quantization"], settings["deadline_seconds"], sep="\n")
for chunk, delay in settings["delay_seconds"].items():
    print("--delay-chunk", f"{chunk}={delay}", sep="\n")
for chunk in settings["drop_chunks"]:
    print("--duet-drop-chunk", chunk, sep="\n")
PY
)
mapfile -t config <<<"$values"

for scenario in clean faults; do
    stage="$run/stream/$scenario"
    mkdir -p "$stage"
    if [ -s "$stage/$role-exit" ]; then
        [ "$(cat "$stage/$role-exit")" = 0 ]
        continue
    fi
    [ ! -e "$stage/duet-$role" ]
    if [ "$role" = cloud ]; then
        until [ -f "$stage/duet-edge/stream.jsonl" ] && gpus=$(pair) && [ -n "$gpus" ]; do
            if [ -s "$stage/edge-exit" ]; then exit 1; fi
            sleep 15
        done
        deps=$(cat /data/ecovideo/logs/local-deps.path)
        gpu_args=(--gpus "\"device=$gpus\"")
        role_args=(--port 0 --large-device cuda:0 --small-device cuda:1 --aux-device cuda:1 --skip-video)
        if [ "$scenario" = faults ]; then role_args+=("${config[@]:6}"); fi
    else
        until idle=$(python3 scripts/cuda_resources.py) && [ -n "$idle" ]; do sleep 15; done
        read -r _ minor gpus <<<"$(head -1 <<<"$idle")"
        deps=/data/ecovideo/docker-deps
        gpu_args=(--device /dev/nvidiactl --device /dev/nvidia-uvm --device "/dev/nvidia$minor"
            -e LD_LIBRARY_PATH=/driver:/usr/local/cuda/lib64 -e "CUDA_VISIBLE_DEVICES=$gpus")
        for library in libcuda.so.1 libnvidia-ptxjitcompiler.so.1 libnvidia-nvvm.so.4; do
            path=$(/sbin/ldconfig -p | awk -v lib="$library" '$1 == lib && !p {p=$NF} END {print p}')
            if [ -n "$path" ]; then gpu_args+=(-v "$(readlink -f "$path"):/driver/$library:ro"); fi
        done
        role_args=(--wait-for-cloud "/project/$relative/stream/$scenario/duet-cloud/stream.jsonl"
            --large-device cuda:0 --small-device cuda:0 --aux-device cuda:0)
    fi
    printf '%s %s %s %s %s\n' "$(date -Is)" "$(hostname)" "$role" "$scenario" "$gpus"
    result=0
    docker run --rm --user "$(id -u):$(id -g)" "${gpu_args[@]}" --network host \
        -e HOME=/tmp -e DISABLE_SAGEATTENTION=1 -e HF_HUB_OFFLINE=1 -e TRANSFORMERS_OFFLINE=1 \
        -e OMP_NUM_THREADS=8 -e MKL_NUM_THREADS=8 -e "PYTHONPATH=/project/$relative/source:/deps" \
        -v /data/ecovideo:/project -v /data/models:/data/models:ro -v "$deps:/deps:ro" \
        -w "/project/$relative/source" pytorch/pytorch:2.4.0-cuda12.4-cudnn9-devel \
        python -u -m ecovideo.duet_stream --role "$role" --address "$address" --socket-timeout 2700 \
        --upstream /project/upstream --large /data/models/Krea-Realtime-14B/krea-realtime-video-14b.safetensors \
        --small /data/models/Self-Forcing/checkpoints/self_forcing_dmd.pt --wan /data/models/Wan2.1-T2V-1.3B \
        --prompt "${config[0]}" --seed "${config[1]}" --context-frames "${config[2]}" --chunks "${config[3]}" \
        --duet-quantization "${config[4]}" --deadline "${config[5]}" "${role_args[@]}" \
        --output "/project/$relative/stream/$scenario/duet-$role" 9>&- || result=$?
    printf '%s\n' "$result" >"$stage/.$role-exit"
    mv "$stage/.$role-exit" "$stage/$role-exit"
    [ "$result" = 0 ]
    until [ -s "$stage/cloud-exit" ] && [ -s "$stage/edge-exit" ]; do sleep 10; done
    [ "$(cat "$stage/cloud-exit")" = 0 ] && [ "$(cat "$stage/edge-exit")" = 0 ]
done
