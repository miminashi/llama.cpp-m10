#!/bin/bash
# Power t120h-m10 on (if needed), wait for SSH, take the lock and check the GPUs.
# Exit codes: 0 = ready, 1 = power-on or SSH failed, 3 = lock held by someone else, 4 = GPU check failed
set -u

S=/home/ubuntu/.local/share/claude-marketplaces/llm-server-ops/plugins/llm-server-ops/skills/gpu-server/scripts
H=t120h-m10
SSH="ssh -o ConnectTimeout=5 -o BatchMode=yes"

ilo_health() {
    (
        set -a; . ~/.config/gpu-server/.env; set +a
        A="$ILO_T120H_M10_USER:$ILO_T120H_M10_PASS"
        curl -sk -m 20 -u "$A" "https://$ILO_T120H_M10_HOST/redfish/v1/Systems/1/" | jq -c '{PowerState, Health:.Status.Health, Post:.Oem.Hpe.PostState}'
        curl -sk -m 20 -u "$A" "https://$ILO_T120H_M10_HOST/redfish/v1/Systems/1/LogServices/IML/Entries/?\$expand=." | jq -r '.Members | sort_by(.Created) | .[-3:][] | "\(.Created) [\(.Severity)] \(.Message)"'
    ) >&2
}

if [ "$($S/power-ctl.sh $H status 2>/dev/null)" != "On" ]; then
    $S/power-ctl.sh $H on || { ilo_health; exit 1; }
fi

up=0
for i in $(seq 1 60); do
    if $SSH $H true 2>/dev/null; then up=1; break; fi
    sleep 10
done
if [ $up -ne 1 ]; then
    echo "$H: SSH not up after 10 min" >&2
    ilo_health
    exit 1
fi

# a lock held from this host (session id "<hostname>-<pid>-<time>") is ours
holder=$($SSH $H 'readlink /tmp/gpu-server-locks/t120h-m10.lock 2>/dev/null')
if [ -n "$holder" ] && [ "${holder%-*-*}" = "$(hostname)" ]; then
    echo "Lock already held by this host: $holder"
else
    $S/lock.sh $H || exit 3
fi

n=$($SSH $H 'nvidia-smi --query-gpu=index --format=csv,noheader | wc -l')
if [ "$n" != "16" ]; then
    echo "$H: expected 16 GPUs, found $n" >&2
    exit 4
fi
$SSH $H 'nvidia-smi --query-gpu=index,temperature.gpu,power.draw --format=csv,noheader | tr "\n" " "; echo'
echo "$H: ready"
