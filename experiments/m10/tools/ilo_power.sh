#!/bin/bash
# print t120h-m10 total power from iLO (watts); credentials from the gpu-server env file, never printed
set -a; . "${XDG_CONFIG_HOME:-$HOME/.config}/gpu-server/.env"; set +a
curl -sk -m 10 -u "$ILO_T120H_M10_USER:$ILO_T120H_M10_PASS" "https://$ILO_T120H_M10_HOST/redfish/v1/Chassis/1/Power" | jq -r '.PowerControl[0].PowerConsumedWatts'
