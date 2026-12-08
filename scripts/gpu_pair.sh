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
