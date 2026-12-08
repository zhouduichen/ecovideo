#!/usr/bin/env bash
set -eu

run=$1
baseline=$2
host_type=$3
relative=${run#/data/ecovideo/}
source_dir="$run/generation-source"
cd "$source_dir"
source scripts/gpu_pair.sh
exec 9>"$run/workers/.generation-$host_type.lock"
flock -n 9

if [ "$host_type" = cloud ]; then
    # A cold cloud job may have opened its log before loading the second GPU.
    while [ -s "$run/workers/duet-cloud.pid" ]; do
        duet_pid=$(cat "$run/workers/duet-cloud.pid")
        state=$(ps -p "$duet_pid" -o stat= || true)
        case "$state" in ""|Z*) break ;; esac
        if grep -q '"event": "listening"' "$run/stream/faults/duet-cloud/stream.jsonl" 2>/dev/null; then break; fi
        sleep 15
    done
    until gpus=$(pair) && [ -n "$gpus" ]; do sleep 15; done
    deps=$(cat /data/ecovideo/logs/local-deps.path)
    gpu_args=(--gpus "\"device=$gpus\"")
else
    while true; do
        idle=$(python3 scripts/cuda_resources.py)
        mapfile -t cards < <(awk '$1 > 0' <<<"$idle" | tail -2)
        if [ "${#cards[@]}" = 2 ]; then break; fi
        sleep 15
    done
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
printf '%s starting paired generation on %s\n' "$(date -Is)" "$worker"
docker run --rm --user "$(id -u):$(id -g)" "${gpu_args[@]}" --network none \
    -e HOME=/tmp -e DISABLE_SAGEATTENTION=1 -e HF_HUB_OFFLINE=1 -e TRANSFORMERS_OFFLINE=1 \
    -e OMP_NUM_THREADS=8 -e MKL_NUM_THREADS=8 -e "PYTHONPATH=/project/$relative/generation-source:/deps" \
    -v /data/ecovideo:/project -v /data/models:/data/models:ro -v "$deps:/deps:ro" \
    -w "/project/$relative/generation-source" pytorch/pytorch:2.4.0-cuda12.4-cudnn9-devel \
    python -u -m ecovideo.followup --baseline "/project/${baseline#/data/ecovideo/}" \
    --plan benchmarks/followup.json --worker "$worker" --output "/project/$relative" \
    --upstream /project/upstream --large /data/models/Krea-Realtime-14B/krea-realtime-video-14b.safetensors \
    --small /data/models/Self-Forcing/checkpoints/self_forcing_dmd.pt --wan /data/models/Wan2.1-T2V-1.3B \
    --large-device cuda:0 --small-device cuda:1 --aux-device cuda:1 9>&-
