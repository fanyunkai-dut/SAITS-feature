#!/usr/bin/env bash
set -u

ROOT="/home/fanyunkai/FYK_Saits_feature/other_models"
PKG="$ROOT/benchmark_baselines_package"
PY="/home/fanyunkai/.conda/envs/tf_env_gpu/bin/python"
LOG_DIR="$ROOT/logs"
RESULT_ROOT="$ROOT/baseline_benchmark_results"
STATUS_CSV="$LOG_DIR/run_status.csv"

mkdir -p "$LOG_DIR" "$RESULT_ROOT"

if [ ! -f "$STATUS_CSV" ]; then
  echo "config,model,seed,status,start_time,end_time,exit_code" > "$STATUS_CSV"
fi

cd "$PKG" || exit 1

for cfg in seed_configs/*.yaml; do
  base="$(basename "$cfg" .yaml)"
  model="${base%_seed*}"
  seed="${base##*_seed}"
  out_dir="$RESULT_ROOT/$model/seed$seed/results"
  log_file="$LOG_DIR/${base}.log"
  start_time="$(date '+%Y-%m-%d %H:%M:%S')"

  if [ "$model" = "knn" ]; then
    end_time="$(date '+%Y-%m-%d %H:%M:%S')"
    echo "$cfg,$model,$seed,skipped_knn,$start_time,$end_time,0" | tee -a "$STATUS_CSV"
    continue
  fi

  if [ -f "$out_dir/test_metrics_by_length.csv" ]; then
    end_time="$(date '+%Y-%m-%d %H:%M:%S')"
    echo "$cfg,$model,$seed,skipped_existing,$start_time,$end_time,0" | tee -a "$STATUS_CSV"
    continue
  fi

  echo "[$start_time] RUN $cfg" | tee "$log_file"
  "$PY" benchmark_baselines.py --config "$cfg" >> "$log_file" 2>&1
  code=$?
  end_time="$(date '+%Y-%m-%d %H:%M:%S')"

  if [ "$code" -eq 0 ]; then
    status="done"
  else
    status="failed"
  fi
  echo "$cfg,$model,$seed,$status,$start_time,$end_time,$code" | tee -a "$STATUS_CSV"
done

"$PY" scripts/aggregate_baseline_results.py \
  --root "$RESULT_ROOT" \
  --out "$RESULT_ROOT/summary_all_models.csv" \
  > "$LOG_DIR/aggregate.log" 2>&1
echo "aggregate_exit_code=$?" >> "$LOG_DIR/aggregate.log"
