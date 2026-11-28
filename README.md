# Forecasting Capital Bikeshare Station Demand with a Spatiotemporal Transformer

Dharmesh Sharma and Rushil Shetty · Deep Learning (MSML 612, transformer track) · University of Maryland

Given the previous 168 hours of hourly departures and arrivals at every Capital Bikeshare station
(plus observed weather and the calendar), we forecast departures and arrivals at each of 629
stations for each of the next 24 hours, with 10th / 50th / 90th percentile intervals.
Everything is trained from random initialization; the transformer (attention, encoder, positional
encoding) is written from scratch in PyTorch and checked against PyTorch's built-in modules.

## Results (2025 test set, trips per station-hour, mean ± std over 3 seeds)

| Model | Test MAE | Test RMSE | Skill vs. seasonal week |
|---|---|---|---|
| Seasonal naive (previous week) | 0.769 | 1.661 | 0.0% |
| DLinear | 0.643 ± 0.002 | 1.355 ± 0.003 | +16.4% |
| LSTM | 0.620 ± 0.002 | 1.410 ± 0.006 | +19.3% |
| PatchTST | 0.581 ± 0.000 | 1.273 ± 0.001 | +24.4% |
| iTransformer | 0.581 ± 0.001 | 1.264 ± 0.003 | +24.4% |
| **Ours, step 4 (spatial attention)** | **0.579 ± 0.000** | 1.259 ± 0.002 | **+24.6%** |
| Ours, step 5 (full model, quantiles) | 0.580 ± 0.002 | **1.254 ± 0.007** | +24.6% |

Full tables (ablation ladder, horizons, busy vs. quiet stations, interval coverage) are in
[`results/tables/summary.md`](results/tables/summary.md); figures are in [`results/figures/`](results/figures/).

## Repository layout

```
scripts/
  download_trips.py        monthly trip CSVs 2021-2025 -> data/raw/trips/
  fetch_weather.py         hourly DC weather (Open-Meteo) -> data/raw/weather.csv
  build_dataset.py         station x hour grid, outage flags, station metadata -> data/processed/
  eda.py                   EDA figures + dataset statistics -> results/eda/
  uci_pilot.py             pilot: plain transformer + LSTM on UCI Bike Sharing
  collect_results.py       all runs -> results/tables/, results/figures/
  calibrate_and_plot.py    interval calibration (CQR) + prediction plots for the full model
src/
  data/dataset.py          splits (train 2021-23, val 2024, test 2025), scaling, windows, masks
  models/attention.py      from-scratch multi-head attention, positional encoding, encoder
  models/st_transformer.py our model; each ablation step is a config flag
  models/baselines.py      DLinear, PatchTST, iTransformer (compact re-implementations)
  models/lstm.py           LSTM baselines
  metrics.py               MAE, RMSE, CRPS (quantile score), interval coverage, pinball loss
  evaluate.py              seasonal naive baselines, common evaluation
  train.py                 training / early stopping / checkpoint + resume / final evaluation
configs/                   one YAML per experiment (st1..st5 = ablation ladder, + 4 baselines)
slurm/                     Zaratan job scripts (train, submit_all, bench)
tests/                     attention vs PyTorch, model shapes, spatial masking, leakage, overfit
results/                   metrics per run (results/runs/<model>/seed<k>/), tables, figures
```

## Reproducing

```bash
pip install -r requirements.txt

# 1. data (about 4 GB of raw CSVs; the processed dataset is ~110 MB)
python scripts/download_trips.py
python scripts/fetch_weather.py
python scripts/build_dataset.py
python scripts/eda.py

# 2. tests
python -m pytest tests -q

# 3. seasonal baselines
python -m src.evaluate --model seasonal_week --split test

# 4. train one model (a GPU is strongly recommended; --smoke runs a tiny check on CPU)
python -m src.train --config configs/st5_quantile.yaml --seed 0

# 5. tables, figures, calibration
python scripts/collect_results.py
python scripts/calibrate_and_plot.py
```

On UMD's Zaratan cluster we trained every config with 3 seeds on 5 GB A100 slices:
`SEEDS="0 1 2" bash slurm/submit_all.sh` (see the comments in `slurm/`).

## Data and leakage rules

- Trips: Capital Bikeshare system data (2021-2025); weather: Open-Meteo historical API.
- Dockless trips without a station are dropped; stations active on at least 50% of days are kept (629).
- Inputs contain only past demand and past observed weather; future hours get calendar features only.
- Targets in system-wide outages and hours before a station opened are masked from the loss and metrics.
- Scalers are fit on 2021-2023 only. `tests/test_dataset.py` checks these rules.

## References

Vaswani et al. 2017 (Transformer) · Kim et al. 2022 (RevIN) · Nie et al. 2023 (PatchTST) ·
Liu et al. 2024 (iTransformer) · Zeng et al. 2023 (DLinear) · Xiong et al. 2020 (Pre-LN) ·
Romano et al. 2019 (conformalized quantile regression) · Fanaee-T 2013 (UCI Bike Sharing) ·
Capital Bikeshare system data · Open-Meteo.
