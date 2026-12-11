# Forecasting Capital Bikeshare Station Demand with a Spatiotemporal Transformer

**Dharmesh Sharma and Rushil Shetty** · Deep Learning (MSML 612, transformer track) · University of Maryland

Given the previous 168 hours of hourly departures and arrivals at every Capital Bikeshare station
(plus observed weather and the calendar), we forecast departures and arrivals at each of 629 stations
for each of the next 24 hours, with 10th / 50th / 90th percentile intervals. The transformer (attention,
encoder, positional encoding) is written from scratch in PyTorch, trained from random initialization,
and checked against PyTorch's built-in modules.

## Results (2025 test year, trips per station-hour, mean ± std over 3 seeds)

| Model | Test MAE | Test RMSE | Skill vs. seasonal week |
|---|---|---|---|
| Seasonal naive (same hour last week) | 0.769 | 1.661 | 0.0% |
| DLinear | 0.643 ± 0.002 | 1.355 ± 0.003 | +16.4% |
| LSTM | 0.620 ± 0.002 | 1.410 ± 0.006 | +19.3% |
| PatchTST | 0.581 ± 0.000 | 1.273 ± 0.001 | +24.4% |
| iTransformer | 0.581 ± 0.001 | 1.264 ± 0.003 | +24.4% |
| **Ours, step 4 (spatial attention)** | **0.579 ± 0.000** | 1.259 ± 0.002 | **+24.6%** |
| Ours, full model (quantile head) | 0.580 ± 0.002 | **1.254 ± 0.007** | +24.6% |

Full model intervals: 71% raw 10–90% coverage, **78.5% after conformal calibration** (target 80%).
All tables (ablation ladder, horizons, busy vs. quiet stations, calibration) are in
[`results/tables/summary.md`](results/tables/summary.md); figures in [`results/figures/`](results/figures/).

---

## Quick start (about 30 minutes on a laptop, no GPU)

```bash
git clone https://github.com/dharmesh-12s/612_Project.git
cd 612_Project
python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python reproduce.py data             # download + build the dataset (~5–15 min, ~4.5 GB of raw CSVs)
python reproduce.py verify           # re-check the reported numbers (~10 min on CPU)
streamlit run app/demo.py            # interactive demo in the browser
```

`verify` ends with `VERIFY: ALL CHECKS PASSED` when every number matches the report.

> **Known issue (December 2026): weather re-download.** Open-Meteo now returns the 2021–2025 weather
> shifted one hour earlier than when we trained (the value labelled 01:00 in October 2026 is now labelled
> 00:00, for 43,801 of 43,824 hours). The trip data (`demand.npy`) and the shipped checkpoints are
> byte-for-byte identical, so a fresh `verify` reproduces every MAE (full model seed 0: 0.5814 vs 0.5811
> reported), but the full model's 10–90% coverage check shows 69.6% instead of 71.1% and is marked FAIL.
> Only the downloaded weather changed; see section 2.

---

## 1. Environment

- Python 3.10–3.12 (tested on 3.10 on UMD Zaratan and 3.12 on Windows).
- `pip install -r requirements.txt` installs PyTorch, NumPy, pandas, matplotlib, PyYAML, requests,
  pytest, tabulate, Streamlit and Altair.
- A GPU is only needed to retrain the models. Evaluation, verification and the demo run on CPU.
- On a cluster whose Python module injects its own packages (for example Zaratan), add
  `unset PYTHONPATH` after activating the virtual environment.

## 2. Data

All data is public; nothing is collected by us.

| Data | Source | Used for |
|---|---|---|
| Trip history 2021–2025 | [Capital Bikeshare system data](https://capitalbikeshare.com/system-data) | main dataset |
| Hourly weather, Washington DC | [Open-Meteo historical API](https://open-meteo.com/en/docs/historical-weather-api) (free, no key) | inputs |
| UCI Bike Sharing `hour.csv` | [UCI ML Repository](https://doi.org/10.24432/C5W894) | pilot only |

`python reproduce.py data` runs, in order:

```bash
python scripts/download_trips.py     # 60 monthly CSVs -> data/raw/trips/        (~2 min, ~4.5 GB)
python scripts/fetch_weather.py      # hourly weather  -> data/raw/weather.csv   (seconds)
python scripts/build_dataset.py      # -> data/processed/{demand.npy, hours.csv, stations.csv}  (~2 min, ~110 MB)
python scripts/eda.py                # -> results/eda/ (figures + dataset_stats.csv)
```

Expected output of `build_dataset.py`: 43,824 hours, 629 stations kept of 868, 19,543,056 departures.
`data/` is git-ignored; the raw CSVs can be deleted after the build.

**Weather alignment.** The models were trained on weather downloaded from Open-Meteo in October 2026.
A re-download in December 2026 returned the same values shifted one hour earlier. Because the model was
trained on the original alignment, results from freshly downloaded weather differ slightly from the report:
test MAE is essentially unchanged, while interval coverage drops by about 1.5 points. To reproduce the
reported numbers exactly, use the October weather file (available from the authors on request).

## 3. Reproducibility pipeline: `reproduce.py`

```bash
python reproduce.py <stage> [<stage> ...]      # stages run in the order given
python reproduce.py all                        # data, test, baselines, train, collect, calibrate
```

| Stage | What it does | Time |
|---|---|---|
| `data` | download, build `data/processed/`, EDA | ~5–15 min |
| `test` | 28 unit tests: attention vs PyTorch, model shapes, neighbor-only spatial attention, leakage, overfit | ~1 min |
| `baselines` | seasonal naive baselines on 2024 and 2025 → `results/seasonal_*.csv` | ~2 min |
| `train` | all 9 configs × 3 seeds (`--seeds 0 1 2`); add `--slurm` to submit on a Slurm cluster instead | ~31 GPU-hours |
| `collect` | `results/runs/` → `results/tables/` and `results/figures/` | seconds |
| `calibrate` | conformal calibration of the intervals + prediction plots | ~45 min CPU, minutes on GPU |
| `verify` | quick check of every reported number (below) | ~10 min CPU |

**What `verify` checks** (it needs only `data/processed/`):
1. Recomputes the seasonal baselines from the data and compares them with the report.
2. Rebuilds every table from the committed per-run metrics in `results/runs/` and compares each model's
   3-seed mean test MAE with the report.
3. Re-runs the shipped trained checkpoints (`app/checkpoints/`: full model and PatchTST, seed 0) on the
   2025 test windows and compares MAE and interval coverage with the values we measured.

To retrain from scratch instead, run `python reproduce.py train collect calibrate`; with `results/runs/`
regenerated, the tables and figures are rebuilt from your own runs.

## 4. Training

One run:

```bash
python -m src.train --config configs/st5_quantile.yaml --seed 0
python -m src.train --config configs/st5_quantile.yaml --smoke    # 1-minute end-to-end check, CPU is fine
```

Each run writes `results/runs/<config>/seed<k>/`: `history.csv` (loss curves), `metrics_val.csv`,
`metrics_test.csv`, `run_info.json` and `best.pt` (git-ignored). Runs resume automatically from
`state.pt` if interrupted.

| Config | What it is |
|---|---|
| `st1_plain` … `st5_quantile` | ablation ladder: plain encoder → + RevIN/patching/Pre-LN → + embeddings → + spatial attention → + quantile head |
| `lstm`, `dlinear`, `patchtst`, `itransformer` | baselines, trained from scratch on the same windows |

**On UMD Zaratan** (what we used: 1/7-A100 slices, 5 GB):

```bash
cd ~/scratch.msml612/612_Project
module load python && source ~/scratch.msml612/venvs/bike/bin/activate
sbatch slurm/bench.sbatch                       # optional: time + memory of every config (~2 SU)
SEEDS="0 1 2" bash slurm/submit_all.sh          # all 27 runs
squeue -u $USER                                 # wait until empty
```

Then copy `results/runs/` back and run `python reproduce.py collect calibrate`.
The account name and paths are set at the top of `slurm/train.sbatch`.

## 5. Live demo

```bash
streamlit run app/demo.py
```

Opens in the browser. Pick any hour in 2024–2025 (never seen in training). Tabs:
- **System map**: stations predicted to run empty or fill up over the next hours, and how many of those
  alerts came true.
- **Station forecast**: 24-hour forecast with the calibrated 10–90% band against what actually happened.
- **Dock details**: one station's statistics, typical weekday/weekend profile, monthly trips, and the 15
  nearest stations its spatial attention uses.
- **Compare models**: our model vs PatchTST vs the seasonal baseline on the same station and hour.
- **How it works**: architecture and ablation table.
- Sidebar toggle: treat the next 24 hours as a holiday (what-if).

It needs `data/processed/` and uses the checkpoints committed in `app/checkpoints/`.

## 6. Repository layout

```
reproduce.py               one-command pipeline (data, test, baselines, train, collect, calibrate, verify)
app/demo.py                Streamlit demo;  app/checkpoints/ = trained full model + PatchTST (seed 0)
configs/                   one YAML per experiment
scripts/                   download_trips, fetch_weather, build_dataset, eda, uci_pilot,
                           collect_results, calibrate_and_plot
src/data/dataset.py        splits (train 2021-23, val 2024, test 2025), scaling, windows, masks
src/models/attention.py    from-scratch multi-head attention, positional encoding, encoder
src/models/st_transformer.py  our model; each ablation step is a config flag
src/models/baselines.py    DLinear, PatchTST, iTransformer (compact re-implementations)
src/models/lstm.py         LSTM baselines
src/metrics.py             MAE, RMSE, CRPS (quantile score), interval coverage, pinball loss
src/evaluate.py            seasonal baselines and shared evaluation
src/train.py               training, early stopping, checkpoint/resume, final evaluation
slurm/                     Zaratan job scripts
tests/                     unit tests
results/                   per-run metrics, tables, figures, EDA
```

## 7. Data handling and leakage rules

- Dockless trips without a station are dropped (~15%); stations active on ≥50% of days are kept (629).
- Inputs contain only past demand and past observed weather; future hours get calendar features only.
- Targets in system-wide outages (34 hours) and before a station opened are masked from loss and metrics.
- Scalers are fit on 2021–2023 only; splits never share a target hour. `tests/test_dataset.py` checks these.

## References

Vaswani et al. 2017 (Transformer) · Kim et al. 2022 (RevIN) · Nie et al. 2023 (PatchTST) ·
Liu et al. 2024 (iTransformer) · Zeng et al. 2023 (DLinear) · Xiong et al. 2020 (Pre-LN) ·
Romano et al. 2019 (conformalized quantile regression) · Fanaee-T 2013 (UCI Bike Sharing) ·
Capital Bikeshare system data · Open-Meteo.
