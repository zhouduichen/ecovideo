#!/usr/bin/env bash
set -eu
umask 0002

run_dir=$1
source_run=$2
mode=$3
python=/data/ecovideo/venv/bin/python
host=$(hostname -s)
cd "$run_dir/source"
if [ -f "$run_dir/quality-worker-exit" ]; then exit 0; fi
exec 9>>"$run_dir/.active-quality-worker.lock"

printf '%s on %s waiting for metric weights, prepared frames and an idle GPU\n' "$(date -Is)" "$host"
while true; do
    if [ -f "$run_dir/quality-worker-exit" ]; then exit 0; fi
    if [ "$mode" = native ] && ! test -f "$run_dir/timing-worker-exit"; then sleep 15; continue; fi
    if ! test -f "$run_dir/metric-dependencies-ready" || ! test -f "$run_dir/metric-weights-ready" ||
       ! test -s "$run_dir/metric-weights/musiq_koniq_ckpt-e95806b9.pth" ||
       ! test -s "$run_dir/metric-weights/squeezenet1_1-b8a52dc0.pth"; then
        sleep 15
        continue
    fi
    if ! test -f "$run_dir/prepared-complete.json" &&
       [ -z "$(find "$run_dir/prepared" -name ready.json -print -quit)" ]; then
        sleep 10
        continue
    fi
    if [ "$mode" = native ]; then
        idle=$(nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader,nounits 2>/dev/null || true)
        gpu=$(awk -F, '$2 < 512 && $3 == 0 && !found { print $1; found=1 }' <<<"$idle")
    else
        idle=$(python3 scripts/cuda_resources.py 2>/dev/null || true)
        gpu=$(awk 'NF && !found {print $3; found=1}' <<<"$idle")
    fi
    if [ -n "$gpu" ] && flock -n 9; then break; fi
    sleep 30
done

if [ -f "$run_dir/quality-worker-exit" ]; then exit 0; fi
printf '%s %s scoring on GPU %s\n' "$(date -Is)" "$host" "$gpu"
# The scorer inherits descriptor 9 and keeps the lock if this launcher exits.
if env CUDA_VISIBLE_DEVICES="$gpu" OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
    "$python" -u -m ecovideo.score_quality --source "$source_run" --output "$run_dir" \
    --worker "$host-quality" --device cuda:0 --clip /data/models/clip-vit-large-patch14-336 \
    --musiq-model "$run_dir/metric-weights/musiq_koniq_ckpt-e95806b9.pth" \
    --lpips-backbone "$run_dir/metric-weights/squeezenet1_1-b8a52dc0.pth" --require-optional; then
    printf '%s\n' 0 >"$run_dir/quality-worker-exit.tmp"
    mv "$run_dir/quality-worker-exit.tmp" "$run_dir/quality-worker-exit"
else
    printf '%s\n' 'Quality worker failed. Another host can score the remaining cases.'
    exit 1
fi
