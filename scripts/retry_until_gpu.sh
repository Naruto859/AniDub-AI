#!/usr/bin/env bash
# Keep retrying the Kaggle GPU job until one run actually completes.
# The free T4 pool often parks a kernel in "queued" for hours and then cancels it,
# so a single push is not evidence that the pipeline is broken.
set -u
cd /root/AniDub-AI || exit 1

OUT=outputs/test_ep_hindi.mp4
IN=/root/.hermes/cache/scratch/anidub_test_ep.mp4
LOG=work/retry_loop.log

if [ ! -f "$IN" ]; then
  ffmpeg -nostdin -y -v error -f lavfi -i "color=c=0x101820:s=720x1280:r=24" \
    -i samples/sung_jinwoo_clean.wav -shortest -c:v libx264 -pix_fmt yuv420p \
    -c:a aac -b:a 128k -t 15 "$IN" || exit 1
fi

for attempt in $(seq 1 10); do
  if [ -s "$OUT" ]; then
    echo "[retry] output present, stopping" >> "$LOG"
    exit 0
  fi
  echo "[retry] attempt $attempt at $(date -u +%H:%M:%S)" >> "$LOG"
  .venv/bin/anidub dub --input "$IN" --lang en --max-segments 6 \
    --out "$OUT" --poll 45 --job "auto$attempt" >> "$LOG" 2>&1
  echo "[retry] attempt $attempt finished rc=$? at $(date -u +%H:%M:%S)" >> "$LOG"
  sleep 600
done
echo "[retry] gave up after 10 attempts" >> "$LOG"
exit 1
