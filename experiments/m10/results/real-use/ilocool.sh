#!/bin/bash
# ilocool.sh [MODE] ; show, or set and show, the iLO cooling mode of t120h-m10
set -a; . ~/.config/gpu-server/.env; set +a
H=ILO_T120H_M10_HOST; U=ILO_T120H_M10_USER; P=ILO_T120H_M10_PASS
c() { printf 'user = "%s:%s"\n' "${!U}" "${!P}" | curl -sk -K - "$@" "https://${!H}/redfish/v1/Chassis/1/Thermal/"; }
[ -n "$1" ] && { c -X PATCH -H 'Content-Type: application/json' -d "{\"Oem\":{\"Hpe\":{\"ThermalConfiguration\":\"$1\"}}}" | grep -o 'MessageId[^,}]*'; sleep 20; }
c | python3 -I -c 'import json,sys; d=json.load(sys.stdin); print(d["Oem"]["Hpe"]["ThermalConfiguration"], "fans", [f.get("Reading") for f in d["Fans"]], "inlet", [t.get("ReadingCelsius") for t in d["Temperatures"] if "Inlet" in t["Name"]])'
