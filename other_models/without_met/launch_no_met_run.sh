#!/usr/bin/env bash
set -euo pipefail

ROOT="/home/fanyunkai/FYK_Saits_feature/other_models/without_met"
cd "$ROOT"
mkdir -p logs
chmod +x run_no_met_all_seed_baselines.sh

if [ -f baseline_no_met_run.pid ]; then
  old_pid="$(cat baseline_no_met_run.pid || true)"
  if [ -n "$old_pid" ] && kill -0 "$old_pid" 2>/dev/null; then
    echo "already_running pid=$old_pid"
    ps -p "$old_pid" -o pid,ppid,stat,etime,cmd
    exit 0
  fi
fi

nohup ./run_no_met_all_seed_baselines.sh > logs/master_run.log 2>&1 &
pid=$!
echo "$pid" > baseline_no_met_run.pid
echo "started pid=$pid"
ps -p "$pid" -o pid,ppid,stat,etime,cmd
