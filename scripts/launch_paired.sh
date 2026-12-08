#!/usr/bin/env bash
set -euo pipefail
umask 0002

run_dir=$1
driver_mode=$2
project_dir=${run_dir%%/runs/*}
run_path="/project/${run_dir#"$project_dir/"}"
image=pytorch/pytorch:2.4.0-cuda12.4-cudnn9-devel
image_id=sha256:a9b5a242234902cf7cff61e28df13f6494341647cef9f763d469a45295d0ae70
host=$(hostname -s)
cd "$run_dir"
exec 9>"workers/.lock-$host"
flock -n 9
printf '%s queued on %s (%s)\n' "$(date -Is)" "$host" "$driver_mode"

if [ "$driver_mode" = manual ]; then
    deps_dir=$project_dir/docker-deps
    if [ "$(docker image inspect --format '{{.Id}}' "$image" 2>/dev/null || true)" != "$image_id" ]; then
        archive=$project_dir/runtimes/pytorch-2.4.0-cu124-a9b5a2422349.tar
        printf '%s\n' 'Waiting for the shared copy of the pinned container image'
        until test -f "$archive"; do sleep 30; done
        docker image load -i "$archive"
    fi
else
    deps_dir=$(cat "$project_dir/logs/local-deps.path")
    test -f "$deps_dir/READY"
fi
test "$(docker image inspect --format '{{.Id}}' "$image")" = "$image_id"
test -f "$deps_dir/safetensors/__init__.py"
test -f "$deps_dir/transformers/__init__.py"

declare -A active=() slots=() idle=() minor=() uuid=()
driver_mounts=()
if [ "$driver_mode" = manual ]; then
    driver_mounts=(--device /dev/nvidiactl --device /dev/nvidia-uvm -e LD_LIBRARY_PATH=/driver:/usr/local/cuda/lib64)
    for library in libcuda.so.1 libnvidia-ptxjitcompiler.so.1 libnvidia-nvvm.so.4; do
        path=$(/sbin/ldconfig -p | awk -v lib="$library" '$1 == lib && !p {p=$NF} END {print p}')
        if [ -n "$path" ]; then driver_mounts+=(-v "$(readlink -f "$path"):/driver/$library:ro"); fi
    done
fi

scan_idle() {
    idle=()
    local snapshot device number identifier
    if [ "$driver_mode" = manual ]; then
        snapshot=$(python3 source/scripts/cuda_resources.py) || return 1
        while read -r device number identifier; do
            if [ -n "$device" ]; then idle[$device]=1; minor[$device]=$number; uuid[$device]=$identifier; fi
        done <<<"$snapshot"
    else
        snapshot=$(nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader,nounits) || return 1
        while read -r device; do
            if [ -n "$device" ]; then idle[$device]=1; fi
        done < <(awk -F, '$2 < 512 && $3 == 0 {print $1}' <<<"$snapshot")
    fi
    for device in "${!slots[@]}"; do unset 'idle[$device]'; done
}

launch_worker() {
    local first=$1 second=$2 calibration=$3 worker
    local -a mapping flags
    worker=$host-gpu$first$second-$(date +%s%N)
    if [ "$driver_mode" = manual ]; then
        mapping=("${driver_mounts[@]}" --device "/dev/nvidia${minor[$first]}" --device "/dev/nvidia${minor[$second]}"
            -e "CUDA_VISIBLE_DEVICES=${uuid[$first]},${uuid[$second]}")
    else
        mapping=(--gpus "\"device=$first,$second\"")
    fi
    flags=()
    if [ "$calibration" = yes ]; then flags=(--calibrate); cal_worker=$worker; fi
    docker run --rm "${mapping[@]}" --user "$(id -u):$(id -g)" --network none \
        -e HOME=/tmp -e DISABLE_SAGEATTENTION=1 -e HF_HUB_OFFLINE=1 -e TRANSFORMERS_OFFLINE=1 \
        -e OMP_NUM_THREADS=8 -e MKL_NUM_THREADS=8 -e "PYTHONPATH=$run_path/source:/deps" \
        -v "$project_dir:/project" -v "$deps_dir:/deps:ro" -v /data/models:/data/models:ro \
        -w "$run_path/source" "$image" python -u -m ecovideo.batch \
        --suite "$run_path/source/benchmarks/paired.json" --worker "$worker" "${flags[@]}" \
        --upstream /project/upstream \
        --large /data/models/Krea-Realtime-14B/krea-realtime-video-14b.safetensors \
        --small /data/models/Self-Forcing/checkpoints/self_forcing_dmd.pt \
        --wan /data/models/Wan2.1-T2V-1.3B \
        --large-device cuda:0 --small-device cuda:1 --aux-device cuda:1 \
        --chunks 7 --duet-quantization 0.1 --duet-drop-chunk 2 --duet-drop-chunk 3 \
        --output "$run_path" >"workers/$worker.log" 2>&1 9>&- &
    active[$worker]=$!
    slots[$first]=$worker
    slots[$second]=$worker
    printf '%s started %s on GPU %s/%s (PID %s)\n' "$(date -Is)" "$worker" "$first" "$second" "${active[$worker]}"
}

reap_workers() {
    local worker device result
    for worker in "${!active[@]}"; do
        if kill -0 "${active[$worker]}" 2>/dev/null; then continue; fi
        result=0
        wait "${active[$worker]}" || result=$?
        printf '%s exited %s (code %s)\n' "$(date -Is)" "$worker" "$result"
        python3 source/scripts/queue_status.py abandoned "$worker"
        if [ "$worker" = "${cal_worker:-}" ] && ! test -f thresholds.json; then
            if [ -d calibration ]; then
                printf '%s %s\n' "$worker" "$result" >calibration-failed
            else
                rmdir calibration-claim
                host_unavailable=1
            fi
        elif [ "$result" -ne 0 ] && ! test -f "$worker-result.json"; then
            host_unavailable=1
        fi
        unset 'active[$worker]'
        for device in "${!slots[@]}"; do
            if [ "${slots[$device]}" = "$worker" ]; then unset 'slots[$device]'; fi
        done
    done
}

printf '%s\n' 'Runtime ready. Waiting for available GPU pairs.'
while true; do
    reap_workers
    remaining=0
    for worker in "${!active[@]}"; do remaining=1; done
    if [ "${host_unavailable:-0}" -eq 1 ] && [ "$remaining" -eq 0 ]; then
        printf '%s\n' 'Worker startup failed on this host. The shared queue remains available on the other host.'
        exit 1
    fi
    if [ -f calibration-failed ]; then printf '%s\n' 'Calibration failed. See worker log.'; exit 1; fi
    if [ "$(find case-status -maxdepth 1 -name '*.json' | wc -l)" -eq 24 ]; then break; fi
    if [ "${host_unavailable:-0}" -eq 0 ] && [ "$(find claims -maxdepth 1 -type l | wc -l)" -lt 24 ] && scan_idle; then
        for pair in 0,1 2,3 0,2 0,3 1,2 1,3; do
            first=${pair%,*} second=${pair#*,}
            if [ "${idle[$first]:-}${idle[$second]:-}" != 11 ]; then continue; fi
            if [ -f thresholds.json ]; then
                launch_worker "$first" "$second" no
            elif mkdir calibration-claim 2>/dev/null; then
                launch_worker "$first" "$second" yes
            else
                break
            fi
            unset 'idle[$first]' 'idle[$second]'
        done
    fi
    sleep 30
done
if mkdir aggregation-claim 2>/dev/null; then python3 source/scripts/queue_status.py aggregate; fi
printf '%s all 24 case groups reached terminal status\n' "$(date -Is)"
