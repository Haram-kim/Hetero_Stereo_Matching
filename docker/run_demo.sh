#!/bin/bash
# Default container command: run HSM on $DATA/$SEQ (fetched with fetch_dsec_subset.py).
set -e
SEQ=${SEQ:-interlaken_00_c}; DATA=${DATA:-/data/}
if [ ! -f "${DATA}${SEQ}/${SEQ}_image_timestamps.txt" ]; then
  echo "[demo] no data at ${DATA}${SEQ}; run: python3 /opt/docker/fetch_dsec_subset.py /data $SEQ 120"
  echo "[demo] RESULT: FAIL"; exit 1
fi
nvidia-smi --query-gpu=name,temperature.gpu,power.draw --format=csv || true
cd /opt/HSM
exec python3 /opt/docker/run_hsm.py "$DATA" "$SEQ"
