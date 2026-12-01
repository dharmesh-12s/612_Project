"""One-command reproducibility pipeline.

    python reproduce.py verify           # ~20 min on a laptop CPU: re-check the reported numbers
    python reproduce.py all              # everything from raw data (needs a GPU for training, ~25 GPU-hours)
    python reproduce.py <stage> [...]    # run individual stages in order

Stages
    data        download trips + weather, build data/processed/, EDA figures and statistics
    test        unit tests (attention vs PyTorch, shapes, spatial masking, leakage, overfit)
    baselines   seasonal naive baselines on 2024 validation and 2025 test
    train       train all 9 configs x 3 seeds locally (add --slurm to submit them on Zaratan instead)
    collect     results/runs/ -> results/tables/ + results/figures/
    calibrate   conformal interval calibration + prediction plots for the full model
    verify      quick check: rebuild the tables from the committed per-run metrics, rerun the seasonal
                baselines, and re-evaluate the shipped checkpoints (app/checkpoints/) on 2025 test windows,
                comparing every number with the values reported in the paper

Options
    --seeds 0 1 2      seeds for the train stage
    --slurm            submit training jobs with slurm/submit_all.sh instead of running them here
    --stride 24        test-window stride for the checkpoint check in verify (24 = every 2025 hour once)
"""
import argparse
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PY = sys.executable
CONFIGS = ["st1_plain", "st2_revin_patch", "st3_embeddings", "st4_spatial", "st5_quantile",
           "lstm", "dlinear", "patchtst", "itransformer"]

# Reported values (results/tables/main_results.csv) that verify checks against.
REPORTED_TEST_MAE = {"seasonal_week": 0.7685, "seasonal_day": 0.7881, "dlinear": 0.643, "lstm": 0.620,
                     "patchtst": 0.581, "itransformer": 0.581, "st1_plain": 0.597, "st2_revin_patch": 0.580,
                     "st3_embeddings": 0.582, "st4_spatial": 0.579, "st5_quantile": 0.580}
# Shipped seed-0 checkpoints evaluated on every 24th 2025 window (each 2025 hour exactly once).
REPORTED_CKPT_STRIDE24 = {"st5_quantile": {"MAE": 0.5811, "coverage_10_90": 0.7109},
                          "patchtst": {"MAE": 0.5819}}


def run(*cmd):
    print(f"\n$ {' '.join(map(str, cmd))}", flush=True)
    t = time.time()
    subprocess.run([str(c) for c in cmd], cwd=ROOT, check=True)
    print(f"  ({time.time() - t:.0f}s)", flush=True)


def stage_data(a):
    run(PY, "scripts/download_trips.py")
    run(PY, "scripts/fetch_weather.py")
    run(PY, "scripts/build_dataset.py")
    run(PY, "scripts/eda.py")


def stage_test(a):
    run(PY, "-m", "pytest", "tests", "-q")


def stage_baselines(a):
    for m in ("seasonal_day", "seasonal_week"):
        for split in ("val", "test"):
            run(PY, "-m", "src.evaluate", "--model", m, "--split", split)


def stage_train(a):
    if a.slurm:
        run("bash", "slurm/submit_all.sh")       # SEEDS / CONFIGS can be set in the environment
        print("Jobs submitted. When `squeue -u $USER` is empty, run: python reproduce.py collect calibrate")
        return
    for c in CONFIGS:
        for s in a.seeds:
            run(PY, "-m", "src.train", "--config", f"configs/{c}.yaml", "--seed", s)


def stage_collect(a):
    run(PY, "scripts/collect_results.py")


def stage_calibrate(a):
    run(PY, "scripts/calibrate_and_plot.py")


def stage_verify(a):
    sys.path.insert(0, str(ROOT))
    import numpy as np
    import pandas as pd
    import torch
    import yaml
    from src.data.dataset import BikeDataset
    from src.evaluate import station_groups
    from src.train import Windows, build_model, evaluate, headline

    ok = True

    def check(name, got, want, tol):
        nonlocal ok
        good = abs(got - want) <= tol
        ok &= good
        print(f"  {'PASS' if good else 'FAIL'}  {name:42s} got {got:.4f}   reported {want:.4f}   (tol {tol})")

    if not (ROOT / "data/processed/demand.npy").exists():
        sys.exit("data/processed/ is missing: run `python reproduce.py data` first.")

    print("\n[1/3] Seasonal baselines recomputed from the data")
    stage_baselines(a)
    for m in ("seasonal_week", "seasonal_day"):
        df = pd.read_csv(ROOT / f"results/{m}_test.csv")
        check(f"{m} test MAE", df[(df.group == "all") & (df.horizon == "all")]["MAE"].iloc[0],
              REPORTED_TEST_MAE[m], 0.0005)

    print("\n[2/3] Tables rebuilt from the committed per-run metrics (results/runs/)")
    stage_collect(a)
    allm = []
    for m in REPORTED_TEST_MAE:
        if m.startswith("seasonal"):
            continue
        maes = [pd.read_csv(d / "metrics_test.csv").query("group == 'all' and horizon == 'all'")["MAE"].iloc[0]
                for d in sorted((ROOT / "results/runs" / m).glob("seed*")) if (d / "metrics_test.csv").exists()]
        if maes:
            check(f"{m} test MAE (mean of {len(maes)} seeds)", float(np.mean(maes)), REPORTED_TEST_MAE[m], 0.0006)
            allm.append(m)
    if not allm:
        print("  (results/runs/ not found; skipped)")

    print(f"\n[3/3] Shipped checkpoints re-evaluated on 2025 test windows (stride {a.stride})")
    torch.set_num_threads(max(1, torch.get_num_threads()))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_ds, test_ds = BikeDataset("train"), BikeDataset("test")
    win, groups = Windows(train_ds, device), station_groups(train_ds)
    for name, want in REPORTED_CKPT_STRIDE24.items():
        cfg = yaml.safe_load(open(ROOT / f"configs/{name}.yaml"))
        model = build_model(cfg, train_ds, tuple(cfg["train"].get("quantiles", [0.5]))).to(device)
        model.load_state_dict(torch.load(ROOT / f"app/checkpoints/{name}.pt", map_location=device, weights_only=True))
        t = time.time()
        df = evaluate(model, win, test_ds.origins[::a.stride], groups, 8 if device.type == "cuda" else 2,
                      device.type == "cuda")
        mae, cov = headline(df)
        print(f"  {name}: evaluated in {time.time() - t:.0f}s")
        tol = 0.002 if a.stride == 24 else 0.01
        check(f"{name} seed 0 test MAE", mae, want["MAE"], tol)
        if "coverage_10_90" in want:
            check(f"{name} seed 0 10-90% coverage", cov, want["coverage_10_90"], 0.01)

    print("\nVERIFY:", "ALL CHECKS PASSED" if ok else "SOME CHECKS FAILED (see above)")
    if not ok:
        sys.exit(1)


STAGES = {"data": stage_data, "test": stage_test, "baselines": stage_baselines, "train": stage_train,
          "collect": stage_collect, "calibrate": stage_calibrate, "verify": stage_verify}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stages", nargs="+", choices=list(STAGES) + ["all"])
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--slurm", action="store_true")
    ap.add_argument("--stride", type=int, default=24)
    a = ap.parse_args()
    stages = ["data", "test", "baselines", "train", "collect", "calibrate"] if "all" in a.stages else a.stages
    for s in stages:
        print(f"\n===== {s} =====", flush=True)
        STAGES[s](a)


if __name__ == "__main__":
    main()
