#!/usr/bin/env bash
# Detached kernel watcher: polls until terminal state, then pulls the output.
# Usage: watch_kernel.sh <owner/slug> <job_id> [max_minutes]
set -u
REPO=/root/AniDub-AI
OWNER_SLUG="${1:?owner/slug required}"
JOB="${2:?job id required}"
MAXMIN="${3:-720}"
OWNER="${OWNER_SLUG%%/*}"
TOKEN=$(awk -F, -v u="$OWNER" '$1==u {print $2; exit}' "$REPO/config/kaggle_keys.csv")
if [ -z "${TOKEN:-}" ]; then
  TOKEN=$(awk -F, 'NR==1{print $2}' "$REPO/config/kaggle_keys.csv")
fi
# Kaggle CLI 2.x authenticates with an API token; a throwaway HOME keeps any
# cached access_token in the real home from hijacking the session.
export KAGGLE_API_TOKEN="$TOKEN"
export HOME="/root/.anidub-kaggle/$OWNER"
mkdir -p "$HOME/.kaggle"
LOG="$REPO/work/watch_${JOB}.log"
OUT="$REPO/outputs"
mkdir -p "$OUT"
end=$(( $(date +%s) + MAXMIN * 60 ))
while [ "$(date +%s)" -lt "$end" ]; do
  raw=$(timeout 180 /usr/local/bin/kaggle kernels status "$OWNER_SLUG" 2>&1 | grep -v '|' | tail -1)
  echo "[$(date +%H:%M:%S)] $raw" >> "$LOG"
  case "$raw" in
    *COMPLETE*|*ERROR*|*CANCEL*|*FAILED*)
      echo "[$(date +%H:%M:%S)] terminal state, downloading output" >> "$LOG"
      timeout 900 /usr/local/bin/kaggle kernels output "$OWNER_SLUG" -p "$OUT/$JOB" >> "$LOG" 2>&1
      echo "[$(date +%H:%M:%S)] download exit=$?" >> "$LOG"
      break
      ;;
  esac
  sleep 300
done
echo "[$(date +%H:%M:%S)] watcher finished" >> "$LOG"
