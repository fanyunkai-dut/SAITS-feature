# No-meteorology baseline benchmark package (+ BRITS)

This package runs the following baselines under the same data split, sliding-window construction, artificial continuous block masking, missing lengths, and metric format as the current main model, but **without meteorological covariates**:

- MICE
- Random Forest
- RNN
- LSTM
- GAIN
- Transformer
- GRIN
- BRITS-style bidirectional recurrent imputer

Pure SAITS is intentionally not included because it has already been run separately. KNN and SARIMAX are also intentionally excluded.

## Common protocol

- Data format: `[T, S, F]` from `preprocessed_data.npy`
- Targets: `总氮, 总磷, 水温, pH, 溶解氧`
- Window length: `SEQ_LEN=512`
- Window stride: `WINDOW_STRIDE=12`
- Split: `TRAIN_RATIO=0.7`, `VAL_RATIO=0.15`, `TEST_RATIO=0.15`
- Mask mode: `all_targets`
- Missing lengths: `[6, 18, 42, 84, 126, 168, 210, 252]`
- `USE_MET_FEATURES=false` and `meteorological_feature_names=[]` for all configs
- GRIN uses the adjacency matrix as its inherent graph/spatial input, but no meteorological variables.

## Run one model

```bash
conda activate tf_env_gpu
cd /home/fanyunkai/FYK_Saits_feature/baseline_no_met_benchmark
python benchmark_baselines.py --config configs/lstm.yaml
```

## Generate four seed configs

```bash
python scripts/make_seed_configs.py --config_dir configs --out_dir seed_configs
```

This will create files such as:

```text
seed_configs/lstm_seed42.yaml
seed_configs/lstm_seed2024.yaml
seed_configs/lstm_seed3407.yaml
seed_configs/lstm_seed5051.yaml
```

Each generated config writes to:

```text
/home/fanyunkai/FYK_Saits_feature/baseline_no_met_results/<model>/seed<seed>/results
```

## Run all base configs

```bash
python scripts/run_all_baselines.py --config_dir configs
```

## Aggregate results

```bash
python scripts/aggregate_baseline_results.py \
  --root /home/fanyunkai/FYK_Saits_feature/baseline_no_met_results \
  --out /home/fanyunkai/FYK_Saits_feature/baseline_no_met_results/summary_all_models.csv
```

## Outputs

Each run saves:

- `used_config.yaml`
- `resolved_config.yaml`
- `best_model.pt` for deep baselines
- `test_metrics_by_length.csv`
- `per_target_metrics_L{length}.csv` for per-indicator metrics

## Note on BRITS

The included BRITS baseline is a lightweight BRITS-style bidirectional recurrent imputer using masked target sequences and forward/backward time-gap features derived from the mask. It is designed for fair benchmarking under the same window/mask protocol, not as a full reproduction of every detail of the original BRITS implementation.
