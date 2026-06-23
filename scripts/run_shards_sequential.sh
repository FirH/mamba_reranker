#!/usr/bin/env bash
# Wait for shard 2 (PID $1) to finish, then run shards 0 and 1 sequentially.
set -euo pipefail
cd "$(dirname "$0")/.."

SHARD2_PID=${1:-124892}
LOGDIR=logs

echo "[$(date)] Waiting for shard 2 (PID $SHARD2_PID)..."
while kill -0 "$SHARD2_PID" 2>/dev/null; do
    sleep 60
done
echo "[$(date)] Shard 2 finished."

echo "[$(date)] Starting shard 0 (queries 0-666)..."
python scripts/build_cache.py \
    --dataset msmarco-dev \
    --cache-dir cache/msmarco-dev \
    --skip 0 --limit 667 \
    >> "$LOGDIR/cache_shard0.log" 2>&1
echo "[$(date)] Shard 0 finished."

echo "[$(date)] Starting shard 1 (queries 667-1333)..."
python scripts/build_cache.py \
    --dataset msmarco-dev \
    --cache-dir cache/msmarco-dev \
    --skip 667 --limit 667 \
    >> "$LOGDIR/cache_shard1.log" 2>&1
echo "[$(date)] Shard 1 finished."

echo "[$(date)] All shards complete. Total files: $(find cache/msmarco-dev -name '*.npz' | wc -l)"
