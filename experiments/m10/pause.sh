#!/bin/bash
# Stop experiment jobs on t120h-m10, release the lock and power the server off.
# Exit codes: 0 = powered off, 1 = failed, 2 = someone else's llama-server is running (not powered off)
set -u

S=/home/ubuntu/.local/share/claude-marketplaces/llm-server-ops/plugins/llm-server-ops/skills/gpu-server/scripts
H=t120h-m10
SSH="ssh -o ConnectTimeout=5 -o BatchMode=yes"

if $SSH $H true 2>/dev/null; then
    $SSH $H 'pkill -f "/[l]lama-bench"; pkill -f "/[l]lama-perplexity"; pkill -f "/[l]lama-speculative"; pkill -f "/[t]est-backend-ops"; pkill -x nvidia-smi; pkill -f "[m]10-bench/remote_bench.sh"; true'
    if $SSH $H 'pgrep -f "[b]in/llama-server" >/dev/null'; then
        echo "llama-server is running on $H. Not powering off." >&2
        $SSH $H 'ps -o pid,etime,args -p $(pgrep -d, -f "[b]in/llama-server")' >&2
        exit 2
    fi
    $S/unlock.sh $H || true
fi

if [ "$($S/power-ctl.sh $H status 2>/dev/null)" = "Off" ]; then
    echo "$H: already Off"
    exit 0
fi

$S/power-ctl.sh $H off || exit 1
for i in $(seq 1 60); do
    sleep 10
    if [ "$($S/power-ctl.sh $H status 2>/dev/null)" = "Off" ]; then
        echo "$H: powered off"
        exit 0
    fi
done
echo "$H: still not Off after 10 min" >&2
exit 1
