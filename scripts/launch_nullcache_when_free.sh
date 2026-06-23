#!/bin/bash
# Waits until PID 244401 is gone (GPU freed), then launches both null-query
# cache builds in parallel on cuda:0 and cuda:1.
WATCH_PID=244401
LOG_DIR=/mnt/home/firhanih/mamba_reranker/logs
VENV=/mnt/home/firhanih/masters_thesis/bin/python
SCRIPT=/mnt/home/firhanih/mamba_reranker/scripts/build_nullquery_cache.py

echo "[$(date)] Waiting for PID $WATCH_PID to finish..."
while kill -0 $WATCH_PID 2>/dev/null; do
    sleep 60
done
echo "[$(date)] PID $WATCH_PID done. Launching null-query cache builds."

cd /mnt/home/firhanih/mamba_reranker

$VENV -u $SCRIPT \
    --null-query "N/A" \
    --cache-dir cache/msmarco-dev-nullquery-na \
    --device cuda:0 \
    --batch-size 32 \
    > $LOG_DIR/nullcache_na.log 2>&1 &
PID_NA=$!
echo "[$(date)] PID-NA: $PID_NA (null='N/A', cuda:0)"

$VENV -u $SCRIPT \
    --null-query "." \
    --cache-dir cache/msmarco-dev-nullquery-dot \
    --device cuda:1 \
    --batch-size 32 \
    > $LOG_DIR/nullcache_dot.log 2>&1 &
PID_DOT=$!
echo "[$(date)] PID-DOT: $PID_DOT (null='.', cuda:1)"

echo "[$(date)] Both builds launched. Monitor with:"
echo "  tail -f $LOG_DIR/nullcache_na.log"
echo "  tail -f $LOG_DIR/nullcache_dot.log"
