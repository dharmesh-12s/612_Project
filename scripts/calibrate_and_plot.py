"""Interval calibration and prediction plots for the full model (ablation step 5).

Usage (from the repo root; runs on CPU in ~15 min per seed, much faster on a GPU):
    python scripts/calibrate_and_plot.py
    python scripts/calibrate_and_plot.py --seeds 0 --cal-stride 48 --test-stride 24

1. Raw 10-90% intervals from the quantile head.
2. Integer intervals: demand is a count, so [floor(q10), ceil(q90)] is the natural interval.
3. Conformalized quantile regression (CQR, Romano et al. 2019), per station: on 2024
   validation windows compute E = max(q10 - y, y - q90); widen each station's 2025 interval by
   the 80% quantile of its E. Only validation data is used to calibrate, so the test is untouched.

Writes  results/tables/calibration.csv, results/tables/cqr_qhat_seed<k>.npy
        results/figures/predictions_<station>.png, results/figures/calibration_coverage.png
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import yaml

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data.dataset import OUT_LEN, BikeDataset  # noqa: E402
from src.evaluate import station_groups  # noqa: E402
from src.train import Windows, build_model  # noqa: E402

RUN = Path("results/runs/st5_quantile")
TAB, FIG = Path("results/tables"), Path("results/figures")


@torch.no_grad()
def predict(model, win, origins, bs, amp):
    """Yield (origin batch, pred (B,N,24,2,3) sorted, y, mask) as numpy."""
    for i in range(0, len(origins), bs):
        o = origins[i:i + bs]
        x, cal, y, mask = win.batch(o)
        with torch.autocast(win.device.type, dtype=torch.bfloat16, enabled=amp):
            p = model(x, cal)
        yield o, p.float().sort(-1).values.cpu().numpy(), y.cpu().numpy(), mask.cpu().numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--cal-stride", type=int, default=48, help="every k-th 2024 window used to calibrate")
    ap.add_argument("--test-stride", type=int, default=24, help="24 = each 2025 hour exactly once")
    ap.add_argument("--plot-week", default="2025-07-14", help="Monday of the week to plot")
    args = ap.parse_args()
    TAB.mkdir(parents=True, exist_ok=True)
    FIG.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp = device.type == "cuda"
    bs = 8 if amp else 2
    cfg = yaml.safe_load(open("configs/st5_quantile.yaml"))
    train_ds, val_ds, test_ds = (BikeDataset(s) for s in ("train", "val", "test"))
    win = Windows(train_ds, device)
    groups = {k: np.asarray(v, bool) for k, v in station_groups(train_ds).items()}
    st = pd.read_csv("data/processed/stations.csv", dtype={"station_id": str})
    N = train_ds.N

    rows, plot_store = [], {}
    for seed in args.seeds:
        model = build_model(cfg, train_ds, tuple(cfg["train"]["quantiles"])).to(device)
        model.load_state_dict(torch.load(RUN / f"seed{seed}" / "best.pt", map_location=device, weights_only=True))
        model.eval()

        # --- calibrate on 2024: per-station 80% quantile of conformity scores
        scores = [[] for _ in range(N)]
        for _, p, y, m in predict(model, win, val_ds.origins[::args.cal_stride], bs, amp):
            e = np.maximum(p[..., 0] - y, y - p[..., 2])                     # (B, N, 24, 2)
            ok = np.broadcast_to(m[..., None] > 0, e.shape)
            for n in range(N):
                scores[n].append(e[:, n][ok[:, n]])
        qhat = np.array([np.quantile(np.concatenate(s), 0.8) if sum(map(len, s)) else 0.0 for s in scores])
        np.save(TAB / f"cqr_qhat_seed{seed}.npy", qhat)            # per-station widening, used by the demo app

        # --- evaluate on 2025
        acc = {g: {k: 0.0 for k in ("n", "raw", "int", "cqr", "w_raw", "w_int", "w_cqr")} for g in groups}
        test_o = test_ds.origins[::args.test_stride]
        week0 = np.datetime64(pd.Timestamp(args.plot_week))
        for o, p, y, m in predict(model, win, test_o, bs, amp):
            lo, hi = p[..., 0], p[..., 2]
            ilo, ihi = np.floor(lo), np.ceil(hi)
            q = qhat[None, :, None, None]
            clo, chi = np.maximum(lo - q, 0), hi + q
            for g, sel in groups.items():
                mm = (m[:, sel] > 0)[..., None].repeat(2, -1)
                yy = y[:, sel][mm]
                acc[g]["n"] += mm.sum()
                for k, a, b in [("raw", lo, hi), ("int", ilo, ihi), ("cqr", clo, chi)]:
                    a, b = a[:, sel][mm], b[:, sel][mm]
                    acc[g][k] += ((yy >= a) & (yy <= b)).sum()
                    acc[g]["w_" + k] += (b - a).sum()
            if seed == args.seeds[0]:
                for j, oo in enumerate(o):
                    t = test_ds.times[oo]
                    if week0 <= np.datetime64(t) < week0 + np.timedelta64(7, "D"):
                        plot_store[oo] = (p[j], y[j], qhat.copy())
        for g, a in acc.items():
            rows.append({"seed": seed, "group": g, "n_targets": int(a["n"]),
                         **{f"coverage_{k}": a[k] / a["n"] for k in ("raw", "int", "cqr")},
                         **{f"width_{k}": a["w_" + k] / a["n"] for k in ("raw", "int", "cqr")}})
        print(pd.DataFrame(rows[-3:]).round(3).to_string(index=False), flush=True)

    cal = pd.DataFrame(rows)
    cal.to_csv(TAB / "calibration.csv", index=False)
    summary = cal.groupby("group")[[c for c in cal.columns if c.startswith(("coverage", "width"))]].agg(["mean", "std"])
    summary.round(4).to_csv(TAB / "calibration_summary.csv")
    print("\n", summary.round(3).to_string())

    # --- coverage figure
    mean = cal.groupby("group")[["coverage_raw", "coverage_int", "coverage_cqr"]].mean().reindex(["all", "busy", "quiet"])
    fig, ax = plt.subplots(figsize=(6.5, 3.4))
    x = np.arange(3)
    for i, (c, lab) in enumerate([("coverage_raw", "Raw quantiles"), ("coverage_int", "Integer interval"),
                                  ("coverage_cqr", "Conformal (CQR)")]):
        ax.bar(x + (i - 1) * 0.27, mean[c], width=0.27, label=lab)
    ax.axhline(0.8, color="k", ls="--", lw=1, label="Target 80%")
    ax.set_xticks(x, ["All stations", "Busy", "Quiet"])
    ax.set(ylim=(0.5, 1.0), ylabel="Share of 2025 targets inside 10-90% interval",
           title="Interval coverage on the 2025 test set (full model)")
    ax.legend(fontsize=7, loc="lower right")
    fig.tight_layout()
    fig.savefig(FIG / "calibration_coverage.png")
    plt.close(fig)

    # --- prediction plots: one test week, 24 h-ahead forecasts issued at midnight each day
    if plot_store:
        origins = sorted(plot_store)
        busy_rank = st["total_departures"].rank(ascending=False)
        picks = [int(st["total_departures"].idxmax()),
                 int((busy_rank - 60).abs().idxmin()),
                 int((busy_rank - 400).abs().idxmin())]
        for n in picks:
            fig, axes = plt.subplots(2, 1, figsize=(10, 5), sharex=True)
            for c, (ax, lab) in enumerate(zip(axes, ["Departures", "Arrivals"])):
                ts, yy, lo, md, hi, clo, chi = [], [], [], [], [], [], []
                for o in origins:
                    p, y, qh = plot_store[o]
                    ts += list(pd.date_range(test_ds.times[o], periods=OUT_LEN, freq="h"))
                    yy += list(y[n, :, c]); lo += list(p[n, :, c, 0]); md += list(p[n, :, c, 1])
                    hi += list(p[n, :, c, 2])
                    clo += list(np.maximum(p[n, :, c, 0] - qh[n], 0)); chi += list(p[n, :, c, 2] + qh[n])
                ax.fill_between(ts, clo, chi, color="#2F6DB5", alpha=0.12, step="mid", label="10-90% (conformal)")
                ax.fill_between(ts, lo, hi, color="#2F6DB5", alpha=0.30, step="mid", label="10-90% (raw)")
                ax.plot(ts, md, color="#2F6DB5", lw=1.4, label="Median forecast")
                ax.plot(ts, yy, color="k", lw=0.9, marker=".", ms=2.5, label="Actual")
                ax.set_ylabel(f"{lab} / hour")
            axes[0].set_title(f"{st.loc[n, 'name']}: 24 h-ahead forecasts issued at midnight, week of {args.plot_week}")
            axes[0].legend(fontsize=7, ncol=4, loc="upper left")
            fig.tight_layout()
            safe = "".join(ch if ch.isalnum() else "_" for ch in st.loc[n, "name"])[:40]
            fig.savefig(FIG / f"predictions_{safe}.png")
            plt.close(fig)
            print(f"saved predictions_{safe}.png")


if __name__ == "__main__":
    main()
