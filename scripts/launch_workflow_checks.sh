#!/usr/bin/env bash
set -eu

r=$1
role=$2
transition_source=${3:-}
image=pytorch/pytorch:2.4.0-cuda12.4-cudnn9-devel
relative=${r#/data/ecovideo/}
upstream=/project/upstream
large=/data/models/Krea-Realtime-14B/krea-realtime-video-14b.safetensors
small=/data/models/Self-Forcing/checkpoints/self_forcing_dmd.pt
wan=/data/models/Wan2.1-T2V-1.3B
cd "$r/source"
exec 9>"$r/workers/.$role.lock"
flock -n 9

run_container() {
    docker run --rm --user "$(id -u):$(id -g)" \
        -e HOME=/tmp -e DISABLE_SAGEATTENTION=1 -e HF_HUB_OFFLINE=1 -e TRANSFORMERS_OFFLINE=1 \
        -e OMP_NUM_THREADS=8 -e MKL_NUM_THREADS=8 -e "PYTHONPATH=/project/$relative/source:/deps" \
        -v /data/ecovideo:/project -v /data/models:/data/models:ro -v "$deps:/deps:ro" \
        -w "/project/$relative/source" "$@" 9>&-
}

pair() {
    local active inventory idle first second candidate
    active=$(nvidia-smi --query-compute-apps=gpu_uuid --format=csv,noheader) || return 1
    inventory=$(nvidia-smi --query-gpu=index,uuid,memory.used,utilization.gpu --format=csv,noheader,nounits) || return 1
    idle=$(awk -F, -v active="${active//$'\n'/ }" '
        BEGIN {split(active, jobs, " "); for (i in jobs) busy[jobs[i]] = 1}
        {gsub(/[[:space:]]/, ""); if (!($2 in busy) && $3 ~ /^[0-9]+$/ && $3 < 512 && $4 == "0") print $1}
    ' <<<"$inventory") || return 1
    for candidate in 0,1 2,3 0,2 0,3 1,2 1,3; do
        first=${candidate%,*} second=${candidate#*,}
        if grep -qx "$first" <<<"$idle" && grep -qx "$second" <<<"$idle"; then printf '%s\n' "$candidate"; return; fi
    done
}

verify_transition() {
    local gpus=$1 status=0 paired=/data/ecovideo/runs/paired-20261207.1L7QVK
    local values
    values=$(python3 - "$paired" <<'PY'
import json
from pathlib import Path
import sys

root = Path(sys.argv[1])
case = json.loads((root / "evaluation/prompt-10-seed-42/specwm/summary.json").read_text())
thresholds = json.loads((root / "thresholds.json").read_text())
switch = case["prompt_switch"]
print(case["seed"], case["chunks"], case["context_frames"], thresholds["spec_accept"],
      thresholds["spec_reject"], case["prompt"], switch["chunk"], switch["prompt"], sep="\n")
PY
    ) || { printf '%s\n' "$?" >"$r/specwm-transition-exit"; return; }
    local config
    mapfile -t config <<<"$values"
    local project_source="/project/${transition_source#/data/ecovideo/}"
    printf '%s verifying SpecWM prompt switches on %s\n' "$(date -Is)" "$gpus"
    run_container --gpus "\"device=$gpus\"" --network none \
        -e "PYTHONPATH=$project_source:/deps" -w "$project_source" "$image" \
        python -u -m ecovideo.verify_specwm --upstream "$upstream" --large "$large" --small "$small" --wan "$wan" \
        --large-device cuda:0 --small-device cuda:1 --aux-device cuda:1 \
        --spec-transition-refinement --seed "${config[0]}" --chunks "${config[1]}" --context-frames "${config[2]}" \
        --spec-accept "${config[3]}" --spec-reject "${config[4]}" --prompt "${config[5]}" \
        --prompt-switch "${config[6]}" "${config[7]}" --output "/project/$relative/specwm-transition" || status=$?
    printf '%s\n' "$status" >"$r/specwm-transition-exit"
}

if [ "$role" = cloud ]; then
    deps=$(cat /data/ecovideo/logs/local-deps.path)
    if [ ! -s "$r/bigsmall-verification.json" ]; then
        python3 -m ecovideo.verify_bigsmall /data/ecovideo/runs/paired-20261207.1L7QVK >"$r/.bigsmall-verification.json"
        mv "$r/.bigsmall-verification.json" "$r/bigsmall-verification.json"
    fi
    if [ ! -f "$r/specwm-exit" ]; then
        printf '%s waiting for a free SpecWM pair\n' "$(date -Is)"
        until gpus=$(pair) && [ -n "$gpus" ]; do sleep 30; done
        printf '%s verifying SpecWM on %s\n' "$(date -Is)" "$gpus"
        spec_result=0
        run_container --gpus "\"device=$gpus\"" --network none "$image" \
            python -u -m ecovideo.verify_specwm --upstream "$upstream" --large "$large" --small "$small" --wan "$wan" \
            --large-device cuda:0 --small-device cuda:1 --aux-device cuda:1 --chunks 3 \
            --output "/project/$relative/specwm" || spec_result=$?
        printf '%s\n' "$spec_result" >"$r/specwm-exit"
    fi
    [ "$(cat "$r/specwm-exit")" = 0 ]
    printf '%s waiting for an available edge GPU and a free cloud pair\n' "$(date -Is)"
    while true; do
        if gpus=$(pair) && [ -n "$gpus" ]; then
            if [ -n "$(find "$r/workers" -name edge-available -mmin -1 -print -quit)" ]; then break; fi
            if [ -n "$transition_source" ] && [ ! -f "$r/specwm-transition-exit" ]; then verify_transition "$gpus"; fi
        fi
        sleep 20
    done
    printf '%s starting LatentDuet cloud on %s\n' "$(date -Is)" "$gpus"
    cloud_result=0
    run_container --gpus "\"device=$gpus\"" --network host "$image" \
        python -u -m ecovideo.duet_stream --role cloud --address 192.168.0.13 --port 0 \
        --upstream "$upstream" --large "$large" --small "$small" --wan "$wan" \
        --large-device cuda:0 --small-device cuda:1 --aux-device cuda:1 --chunks 4 \
        --duet-quantization 0.1 --duet-drop-chunk 2 --delay-chunk 1=30 --skip-video \
        --output "/project/$relative/duet-cloud" || cloud_result=$?
    printf '%s\n' "$cloud_result" >"$r/cloud-exit"
    [ "$cloud_result" = 0 ]
    for ((attempt = 0; attempt < 12; attempt++)); do
        if [ -s "$r/edge-exit" ]; then break; fi
        sleep 10
    done
    /data/ecovideo/venv/bin/python -m ecovideo.verify_duet "$r" >"$r/.duet-verification.json"
    mv "$r/.duet-verification.json" "$r/duet-verification.json"
    if [ -n "$transition_source" ] && [ ! -f "$r/specwm-transition-exit" ]; then
        until gpus=$(pair) && [ -n "$gpus" ]; do sleep 20; done
        verify_transition "$gpus"
    fi
else
    deps=/data/ecovideo/docker-deps
    ready="$r/workers/edge-available"
    trap 'rm -f "$ready"' EXIT
    printf '%s waiting for an idle edge GPU\n' "$(date -Is)"
    while true; do
        idle=$(python3 scripts/cuda_resources.py)
        if [ -n "$idle" ]; then
            touch "$ready"
            port=$(python3 - "$r/duet-cloud/stream.jsonl" <<'PY'
import json
from pathlib import Path
import sys
path = Path(sys.argv[1])
if path.is_file():
    for line in path.read_text().splitlines():
        try:
            event = json.loads(line)
        except json.JSONDecodeError:
            continue
        if event.get('event') == 'listening':
            print(event['port'])
            break
PY
)
            if [ -n "$port" ]; then break; fi
        else
            rm -f "$ready"
        fi
        sleep 20
    done
    read -r _ minor uuid <<<"$(head -1 <<<"$idle")"
    mounts=(--device /dev/nvidiactl --device /dev/nvidia-uvm --device "/dev/nvidia$minor"
        -e LD_LIBRARY_PATH=/driver:/usr/local/cuda/lib64 -e "CUDA_VISIBLE_DEVICES=$uuid")
    for library in libcuda.so.1 libnvidia-ptxjitcompiler.so.1 libnvidia-nvvm.so.4; do
        path=$(/sbin/ldconfig -p | awk -v lib="$library" '$1 == lib && !p {p=$NF} END {print p}')
        if [ -n "$path" ]; then mounts+=(-v "$(readlink -f "$path"):/driver/$library:ro"); fi
    done
    printf '%s starting LatentDuet edge on %s\n' "$(date -Is)" "$uuid"
    edge_result=0
    run_container "${mounts[@]}" --network host "$image" \
        python -u -m ecovideo.duet_stream --role edge --address 192.168.0.13 --port "$port" --deadline 20 \
        --upstream "$upstream" --large "$large" --small "$small" --wan "$wan" \
        --large-device cuda:0 --small-device cuda:0 --aux-device cuda:0 --chunks 4 \
        --duet-quantization 0.1 --output "/project/$relative/duet-edge" || edge_result=$?
    if [ "$edge_result" = 0 ]; then
        python3 - "$r/duet-edge/stream.jsonl" <<'PY' || edge_result=$?
import json
from pathlib import Path
import sys
rows = [json.loads(line) for line in Path(sys.argv[1]).read_text().splitlines()]
routes = [row["route"] for row in rows if "route" in row]
if routes != ["corrected", "fallback", "fallback", "corrected"]:
    raise SystemExit(f"Unexpected commit routes: {routes}")
if not any(row.get("event") == "discarded" and row["chunk"] == 1 for row in rows):
    raise SystemExit("Missing late correction discard")
if not any(row.get("event") == "shared_history_verified" for row in rows):
    raise SystemExit("Missing shared history verification")
PY
    fi
    printf '%s\n' "$edge_result" >"$r/edge-exit"
    exit "$edge_result"
fi
