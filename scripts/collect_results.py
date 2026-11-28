"""Collect every finished run into the final results tables and figures.

Usage (from the repo root, after copying results/runs from Zaratan):
    python scripts/collect_results.py

Reads   results/runs/<model>/seed<k>/{metrics_val.csv, metrics_test.csv, history.csv, run_info.json}
        results/seasonal_{day,week}_{val,test}.csv
Writes  results/tables/*.csv and results/tables/summary.md
        results/figures/*.png
Numbers are mean ± std over seeds (3 seeds per neural model).
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

RES = Path("results")
TAB, FIG = RES / "tables", RES / "figures"
MODELS = [  # (run name, label, family)
    ("seasonal_day", "Seasonal naive (previous day)", "baseline"),
    ("seasonal_week", "Seasonal naive (previous week)", "baseline"),
    ("dlinear", "DLinear", "baseline"),
    ("lstm", "LSTM", "baseline"),
    ("patchtst", "PatchTST", "baseline"),
    ("itransformer", "iTransformer", "baseline"),
    ("st1_plain", "Ours 1: plain encoder, hourly tokens", "ours"),
    ("st2_revin_patch", "Ours 2: + RevIN, patching, Pre-LN", "ours"),
    ("st3_embeddings", "Ours 3: + time & station embeddings", "ours"),
    ("st4_spatial", "Ours 4: + spatial attention", "ours"),
    ("st5_quantile", "Ours 5: + quantile head (full model)", "ours"),
]
LABEL = {m: l for m, l, _ in MODELS}
SHORT = {"seasonal_day": "Seas. day", "seasonal_week": "Seas. week", "dlinear": "DLinear", "lstm": "LSTM",
         "patchtst": "PatchTST", "itransformer": "iTransformer", "st1_plain": "Ours 1",
         "st2_revin_patch": "Ours 2", "st3_embeddings": "Ours 3", "st4_spatial": "Ours 4",
         "st5_quantile": "Ours 5"}
COLORS = {"baseline": "#9AA5B1", "ours": "#2F6DB5"}
plt.rcParams.update({"figure.dpi": 140, "axes.grid": True, "grid.alpha": 0.3,
                     "axes.spines.top": False, "axes.spines.right": False, "font.size": 9})


def load():
    """Long table: one row per model / seed / split / group / horizon."""
    rows = []
    for name, _, fam in MODELS:
        if name.startswith("seasonal"):
            for split in ("val", "test"):
                f = RES / f"{name}_{split}.csv"
                if f.exists():
                    rows.append(pd.read_csv(f).assign(model=name, seed=0, split=split, family=fam))
            continue
        for d in sorted((RES / "runs" / name).glob("seed*")):
            if not (d / "run_info.json").exists():
                continue
            info = json.load(open(d / "run_info.json"))
            for split in ("val", "test"):
                rows.append(pd.read_csv(d / f"metrics_{split}.csv").assign(
                    model=name, seed=info["seed"], split=split, family=fam,
                    params=info["params"], train_hours=info["train_hours"],
                    best_epoch=info["best_epoch"], epochs_run=info["epochs_run"]))
    df = pd.concat(rows, ignore_index=True)
    df["horizon"] = df["horizon"].astype(str)
    return df


def ms(s, nd=3):
    """'mean ± std' string (std over seeds; '-' when there is a single run)."""
    s = s.dropna()
    if len(s) == 0:
        return "-"
    return f"{s.mean():.{nd}f}" if len(s) == 1 else f"{s.mean():.{nd}f} ± {s.std(ddof=1):.{nd}f}"


def main():
    TAB.mkdir(parents=True, exist_ok=True)
    FIG.mkdir(parents=True, exist_ok=True)
    df = load()
    overall = df[(df.group == "all") & (df.horizon == "all")]
    sw = {s: overall[(overall.model == "seasonal_week") & (overall.split == s)]["MAE"].iloc[0]
          for s in ("val", "test")}

    # ---- Table 1: main comparison --------------------------------------------------------
    t1 = []
    for name, label, fam in MODELS:
        g = overall[overall.model == name]
        if g.empty:
            continue
        v, t = g[g.split == "val"], g[g.split == "test"]
        t1.append({
            "Model": label, "Seeds": len(t),
            "Params": f"{int(t['params'].iloc[0]):,}" if "params" in t and t["params"].notna().any() else "0",
            "Val MAE (2024)": ms(v["MAE"]), "Test MAE (2025)": ms(t["MAE"]), "Test RMSE": ms(t["RMSE"]),
            "Test CRPS": ms(t["CRPS"]) if "CRPS" in t else "-",
            "Test 10-90% coverage": ms(t["coverage_10_90"]) if "coverage_10_90" in t else "-",
            "Skill vs seas. week (val)": f"{1 - v['MAE'].mean() / sw['val']:+.1%}",
            "Skill vs seas. week (test)": f"{1 - t['MAE'].mean() / sw['test']:+.1%}",
            "Train hours / run": f"{t['train_hours'].mean():.2f}" if "train_hours" in t and t["train_hours"].notna().any() else "-",
        })
    t1 = pd.DataFrame(t1)
    t1.to_csv(TAB / "main_results.csv", index=False)

    # ---- Table 2: ablation ladder ---------------------------------------------------------
    ladder = [m for m, _, f in MODELS if f == "ours"]
    t2, prev = [], None
    for m in ladder:
        t = overall[(overall.model == m) & (overall.split == "test")]["MAE"]
        v = overall[(overall.model == m) & (overall.split == "val")]["MAE"]
        t2.append({"Step": LABEL[m], "Val MAE": ms(v), "Test MAE": ms(t),
                   "Change vs previous step (test)": "-" if prev is None else f"{t.mean() - prev:+.4f}",
                   "Relative change": "-" if prev is None else f"{(t.mean() - prev) / prev:+.2%}"})
        prev = t.mean()
    pd.DataFrame(t2).to_csv(TAB / "ablation.csv", index=False)

    # ---- Table 3: by horizon, Table 4: busy vs quiet (test) -------------------------------
    test = df[df.split == "test"]
    hz = (test[(test.group == "all") & (test.horizon != "all")]
          .groupby(["model", "horizon"])["MAE"].mean().unstack())
    hz = hz[["1", "6", "12", "24"]].reindex([m for m, _, _ in MODELS if m in hz.index])
    hz.index = [LABEL[m] for m in hz.index]
    hz.columns = [f"h={c}" for c in hz.columns]
    hz.round(4).to_csv(TAB / "test_mae_by_horizon.csv")

    bq = (test[test.horizon == "all"].groupby(["model", "group"])["MAE"].mean().unstack()
          [["all", "busy", "quiet"]])
    bq = bq.reindex([m for m, _, _ in MODELS if m in bq.index])
    bq.index = [LABEL[m] for m in bq.index]
    bq.columns = ["All stations", "Busy stations", "Quiet stations"]
    bq.round(4).to_csv(TAB / "test_mae_busy_quiet.csv")

    cov = test[(test.model == "st5_quantile") & (test.horizon == "all")].groupby("group")[
        ["MAE", "CRPS", "coverage_10_90"]].agg(["mean", "std"]).round(4)
    cov.to_csv(TAB / "st5_quantile_by_group.csv")

    # ---- summary markdown -------------------------------------------------------------------
    with open(TAB / "summary.md", "w") as f:
        f.write("# Results summary\n\nMAE / RMSE / CRPS in trips per station-hour; mean ± std over seeds.\n\n")
        for title, tab in [("Main comparison", t1), ("Ablation ladder (ours)", pd.DataFrame(t2))]:
            f.write(f"## {title}\n\n{tab.to_markdown(index=False)}\n\n")
        f.write(f"## Test MAE by horizon\n\n{hz.round(4).to_markdown()}\n\n")
        f.write(f"## Test MAE, busy vs quiet stations\n\n{bq.round(4).to_markdown()}\n\n")
        f.write(f"## Full model (step 5), test, by station group\n\n{cov.to_markdown()}\n")

    # ---- Figure: ablation ladder + baselines (test MAE) -----------------------------------
    order = [m for m, _, _ in MODELS if m != "seasonal_day"]
    stats = overall[overall.split == "test"].groupby("model")["MAE"].agg(["mean", "std"]).reindex(order)
    fam = {m: f for m, _, f in MODELS}
    fig, ax = plt.subplots(figsize=(8.5, 3.6))
    x = np.arange(len(stats))
    ax.bar(x, stats["mean"], yerr=stats["std"].fillna(0), capsize=3,
           color=[COLORS[fam[m]] for m in stats.index])
    ax.set_xticks(x, [SHORT[m] for m in stats.index], rotation=0)
    lo = stats["mean"].min()
    ax.set_ylim(lo * 0.95, stats["mean"].max() * 1.03)
    for i, (v, e) in enumerate(zip(stats["mean"], stats["std"].fillna(0))):
        ax.text(i, v + e + 0.003, f"{v:.3f}", ha="center", fontsize=7.5)
    ax.set(ylabel="Test MAE (trips / station-hour)", title="2025 test MAE (mean ± std over 3 seeds; grey = baselines, blue = ours)")
    fig.tight_layout()
    fig.savefig(FIG / "test_mae_all_models.png")
    plt.close(fig)

    # ---- Figure: MAE by horizon --------------------------------------------------------------
    keep = ["seasonal_week", "dlinear", "lstm", "patchtst", "itransformer", "st1_plain", "st4_spatial", "st5_quantile"]
    hzm = (test[(test.group == "all") & (test.horizon != "all")]
           .groupby(["model", "horizon"])["MAE"].mean().unstack()[["1", "6", "12", "24"]])
    fig, ax = plt.subplots(figsize=(6.5, 3.6))
    for m in keep:
        if m in hzm.index:
            ours = fam[m] == "ours"
            ax.plot([1, 6, 12, 24], hzm.loc[m], marker="o", ms=3, lw=2 if ours else 1.2,
                    ls="-" if ours else "--", label=SHORT[m])
    ax.set(xlabel="Forecast horizon (hours ahead)", ylabel="Test MAE", xticks=[1, 6, 12, 24],
           title="Error grows with horizon (2025 test)")
    ax.legend(fontsize=7, ncol=2)
    fig.tight_layout()
    fig.savefig(FIG / "test_mae_by_horizon.png")
    plt.close(fig)

    # ---- Figure: training curves -------------------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    for m in ["st1_plain", "st2_revin_patch", "st4_spatial", "st5_quantile", "patchtst", "itransformer", "lstm"]:
        h = pd.read_csv(RES / "runs" / m / "seed0" / "history.csv")
        axes[0].plot(h.epoch, h.val_MAE, label=SHORT[m], lw=1.8 if fam[m] == "ours" else 1.1,
                     ls="-" if fam[m] == "ours" else "--")
    axes[0].axhline(sw["val"], color="grey", ls=":", lw=1, label="Seas. week")
    axes[0].set(title="Validation MAE during training (seed 0)", xlabel="Epoch", ylabel="Val MAE")
    axes[0].set_ylim(0.55, 0.80)
    axes[0].legend(fontsize=7, ncol=2)
    for s in range(3):
        h = pd.read_csv(RES / "runs" / "st5_quantile" / f"seed{s}" / "history.csv")
        axes[1].plot(h.epoch, h.train_loss, label=f"train pinball, seed {s}")
    axes[1].set(title="Full model: training loss", xlabel="Epoch", ylabel="Pinball loss")
    axes[1].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(FIG / "training_curves.png")
    plt.close(fig)

    print(t1.to_string(index=False))
    print()
    print(pd.DataFrame(t2).to_string(index=False))
    print()
    print(hz.round(4).to_string())
    print()
    print(bq.round(4).to_string())
    print(f"\nWrote {TAB}/ and {FIG}/")


if __name__ == "__main__":
    main()
