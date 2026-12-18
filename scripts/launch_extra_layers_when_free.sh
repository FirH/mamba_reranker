#!/bin/bash
# Extract probe features for layers {1,15,37,43} once the GPUs are free, then run the
# shuffled-label control on them.
#
# Waits for *sustained* idle rather than a specific PID: the RFantibody jobs sharing these
# GPUs spawn a new process per chunk, so a single-PID watch (as in launch_nullcache_when_free.sh)
# would fire in the gap between chunks. Requires FREE_CHECKS consecutive idle polls.

set -u

LAYERS="1 15 37 43"
REPO=/mnt/home/firhanih/mamba_reranker
VENV=/mnt/home/firhanih/masters_thesis/bin/python
LOG_DIR=$REPO/logs
ME=$(whoami)

POLL_SECONDS=60
FREE_CHECKS=3          # consecutive idle polls required (=3 min) before launching

mkdir -p "$LOG_DIR"
cd "$REPO" || exit 1

# Count GPU compute processes NOT owned by me.
foreign_procs() {
    local pids n=0
    pids=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null)
    for p in $pids; do
        [ -z "$p" ] && continue
        local owner
        owner=$(ps -o user= -p "$p" 2>/dev/null | tr -d ' ')
        [ -z "$owner" ] && continue
        [ "$owner" != "$ME" ] && n=$((n+1))
    done
    echo "$n"
}

echo "[$(date)] Waiting for GPUs to clear (need $FREE_CHECKS consecutive idle polls)…"
streak=0
while true; do
    n=$(foreign_procs)
    if [ "$n" -eq 0 ]; then
        streak=$((streak+1))
        echo "[$(date)] GPUs idle ($streak/$FREE_CHECKS)"
        [ "$streak" -ge "$FREE_CHECKS" ] && break
    else
        [ "$streak" -ne 0 ] && echo "[$(date)] busy again ($n foreign procs) — streak reset"
        streak=0
    fi
    sleep $POLL_SECONDS
done

echo "[$(date)] GPUs free. Extracting layers {$LAYERS}."

$VENV -u scripts/extract_probe_layers.py --dataset msmarco --layers $LAYERS \
    --cache-dir cache/probe_features/msmarco_lextra --device cuda:0 --limit 100 \
    > "$LOG_DIR/extract_lextra_msmarco.log" 2>&1 &
PID_MS=$!

$VENV -u scripts/extract_probe_layers.py --dataset dl19 --layers $LAYERS \
    --cache-dir cache/probe_features/dl19_lextra --device cuda:1 \
    > "$LOG_DIR/extract_lextra_dl19.log" 2>&1 &
PID_DL=$!

echo "[$(date)] msmarco PID $PID_MS (cuda:0) · dl19 PID $PID_DL (cuda:1)"
wait $PID_MS; RC_MS=$?
wait $PID_DL; RC_DL=$?
echo "[$(date)] extraction done (msmarco rc=$RC_MS, dl19 rc=$RC_DL)"

if [ $RC_MS -ne 0 ] || [ $RC_DL -ne 0 ]; then
    echo "[$(date)] extraction FAILED — not running control. See $LOG_DIR/extract_lextra_*.log"
    exit 1
fi

# Control is CPU-only; run the two datasets sequentially to keep the box responsive.
$VENV -u scripts/run_shuffled_control_extra_layers.py --dataset msmarco --layers $LAYERS \
    --cache-dir cache/probe_features/msmarco_lextra --out-suffix lextra --device cpu \
    > "$LOG_DIR/control_lextra_msmarco.log" 2>&1
echo "[$(date)] msmarco control rc=$?"

$VENV -u scripts/run_shuffled_control_extra_layers.py --dataset dl19 --layers $LAYERS \
    --cache-dir cache/probe_features/dl19_lextra --out-suffix lextra --device cpu \
    > "$LOG_DIR/control_lextra_dl19.log" 2>&1
echo "[$(date)] dl19 control rc=$?"

echo "[$(date)] ALL DONE → results/probe_shuffled_control_{msmarco,dl19}_lextra.{json,md}"
