"""Interactive demo: station-level bike demand forecasts for Capital Bikeshare.

Run from the repo root:
    pip install -r requirements.txt
    streamlit run app/demo.py

Needs data/processed/ (scripts/build_dataset.py) and the trained checkpoints in app/checkpoints/
(full model and PatchTST, seed 0). Runs on a laptop CPU; each forecast takes about a second.
Only 2024-2025 dates are offered: the models were trained on 2021-2023 and never saw them.
"""
import datetime as dt
import os
import sys
from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st
import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
os.chdir(ROOT)
sys.path.insert(0, str(ROOT))
from src.data.dataset import IN_LEN, OUT_LEN, BikeDataset  # noqa: E402
from src.train import Windows, build_model  # noqa: E402

st.set_page_config(page_title="Bikeshare demand forecast", layout="wide")
CKPT = ROOT / "app" / "checkpoints"
MODEL_FILES = {"Ours (spatiotemporal transformer)": ("configs/st5_quantile.yaml", "st5_quantile"),
               "PatchTST": ("configs/patchtst.yaml", "patchtst")}
COLORS = {"Draining (may run empty)": "#D1495B", "Filling (may run full)": "#2F6DB5", "Balanced": "#B8C0C8"}


# ----------------------------------------------------------------------------- loading
@st.cache_resource(show_spinner="Loading data...")
def load_data():
    ds = BikeDataset("train")                               # holds every hour 2021-2025
    win = Windows(ds, torch.device("cpu"))
    stations = pd.read_csv("data/processed/stations.csv", dtype={"station_id": str})
    return ds, win, stations


@st.cache_resource(show_spinner="Loading models...")
def load_models():
    ds, _, _ = load_data()
    torch.set_num_threads(max(1, os.cpu_count() or 1))
    models = {}
    for label, (cfg_path, name) in MODEL_FILES.items():
        cfg = yaml.safe_load(open(cfg_path))
        m = build_model(cfg, ds, tuple(cfg["train"]["quantiles"]))
        path = CKPT / f"{name}.pt"
        if not path.exists():
            path = ROOT / "results" / "runs" / name / "seed0" / "best.pt"
        m.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
        models[label] = m.eval()
    qpath = CKPT / "st5_qhat.npy"
    qhat = np.load(qpath) if qpath.exists() else np.zeros(ds.N)
    return models, qhat


@st.cache_data(show_spinner="Forecasting all 629 stations...", max_entries=64)
def forecast(origin, model_label, holiday):
    """Returns (pred (N,24,2,Q), actual (N,24,2), mask (N,24), past (N,168,2))."""
    _, win, _ = load_data()
    x, cal, y, mask = win.batch([origin])
    if holiday:
        cal = cal.clone()
        cal[:, IN_LEN:, 3] = 1
    if model_label == "Seasonal naive (same hour last week)":
        pred = x[:, :, :OUT_LEN, :2].unsqueeze(-1)
    else:
        models, _ = load_models()
        with torch.no_grad():
            pred = models[model_label](x, cal).sort(-1).values
    return (pred[0].clamp(min=0).numpy(), y[0].numpy(), mask[0].numpy(), x[0, :, :, :2].numpy())


# ----------------------------------------------------------------------------- sidebar
ds, win, stations = load_data()
times = ds.times
st.sidebar.title("Bikeshare forecast")
st.sidebar.caption("Capital Bikeshare, 629 stations. Trained on 2021-2023; pick any time in 2024-2025.")
day = st.sidebar.date_input("Forecast date", value=dt.date(2025, 7, 15),
                            min_value=dt.date(2024, 1, 1), max_value=dt.date(2025, 12, 30))
hour = st.sidebar.slider("Forecast issued at (hour)", 0, 23, 6, format="%d:00")
t0 = pd.Timestamp(day) + pd.Timedelta(hours=hour)
origin = int(np.searchsorted(times.to_numpy(), np.datetime64(t0)))
origin = min(origin, len(times) - OUT_LEN)
st.sidebar.markdown(f"**Forecasting** {times[origin]:%a %b %d %Y, %H:%M} -> next 24 h")
holiday = st.sidebar.toggle("What if: treat the next 24 h as a holiday", value=False,
                            help="Our model uses the future calendar (weekday, month, holiday), never future weather.")
calibrated = st.sidebar.toggle("Conformal-calibrated intervals", value=True,
                               help="Per-station widening learned on 2024 data (CQR) so ~80% of outcomes fall inside.")

OURS = "Ours (spatiotemporal transformer)"
pred, actual, mask, past = forecast(origin, OURS, holiday)
_, qhat = load_models()
names = stations["name"].tolist()

tab_map, tab_station, tab_compare, tab_about = st.tabs(
    ["System map", "Station forecast", "Compare models", "How it works"])

# ----------------------------------------------------------------------------- tab 1: map
with tab_map:
    c1, c2 = st.columns(2)
    H = c1.slider("Look-ahead window (hours)", 1, 24, 6)
    thr = c2.slider("Alert threshold (net bikes)", 1, 10, 3)
    med = pred[..., pred.shape[-1] // 2]
    net_pred = (med[:, :H, 1] - med[:, :H, 0]).sum(1)
    net_true = (actual[:, :H, 1] - actual[:, :H, 0]).sum(1)
    status = np.where(net_pred <= -thr, "Draining (may run empty)",
                      np.where(net_pred >= thr, "Filling (may run full)", "Balanced"))
    df = stations[["name", "lat", "lng"]].assign(
        status=status, predicted_net=net_pred.round(1), actual_net=net_true.astype(int),
        predicted_departures=med[:, :H, 0].sum(1).round(1), predicted_arrivals=med[:, :H, 1].sum(1).round(1),
        size=np.abs(net_pred))

    drain, fill = status == "Draining (may run empty)", status == "Filling (may run full)"
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Stations predicted to drain", int(drain.sum()))
    k2.metric("Stations predicted to fill", int(fill.sum()))
    k3.metric("Draining alerts that did lose bikes", f"{(net_true[drain] < 0).mean():.0%}" if drain.any() else "-")
    k4.metric("Filling alerts that did gain bikes", f"{(net_true[fill] > 0).mean():.0%}" if fill.any() else "-")

    # zoom onto the dense core of the network (outlying suburban stations are clipped)
    lo_lng, hi_lng = np.percentile(df.lng, [4, 96])
    lo_lat, hi_lat = np.percentile(df.lat, [4, 96])
    scale = 760 / np.radians(hi_lng - lo_lng + 0.01)
    chart = (alt.Chart(df).mark_circle(opacity=0.8, stroke="white", strokeWidth=0.3, clip=True)
             .encode(longitude="lng:Q", latitude="lat:Q",
                     color=alt.Color("status:N", scale=alt.Scale(domain=list(COLORS), range=list(COLORS.values())),
                                     legend=alt.Legend(title=None, orient="top")),
                     size=alt.Size("size:Q", scale=alt.Scale(range=[15, 400]), legend=None),
                     tooltip=["name", "status", "predicted_net", "actual_net",
                              "predicted_departures", "predicted_arrivals"])
             .project(type="mercator", center=[(lo_lng + hi_lng) / 2, (lo_lat + hi_lat) / 2], scale=scale)
             .properties(height=600, width=800))
    st.altair_chart(chart)
    st.caption(f"Net flow = arrivals minus departures over the next {H} h (median forecast). "
               "Draining stations are where rebalancing trucks should bring bikes.")

    a, b = st.columns(2)
    cols = ["name", "predicted_net", "actual_net", "predicted_departures", "predicted_arrivals"]
    a.markdown("**Most likely to run empty**")
    a.dataframe(df.nsmallest(10, "predicted_net")[cols], hide_index=True, width="stretch")
    b.markdown("**Most likely to fill up**")
    b.dataframe(df.nlargest(10, "predicted_net")[cols], hide_index=True, width="stretch")


# ----------------------------------------------------------------------------- tab 2: station
def station_frame(n, pred, actual, past, q):
    hrs_f = pd.date_range(times[origin], periods=OUT_LEN, freq="h")
    hrs_p = pd.date_range(times[origin] - pd.Timedelta(hours=48), periods=48, freq="h")
    rows = []
    for c, lab in enumerate(["Departures", "Arrivals"]):
        lo, md, hi = pred[n, :, c, 0], pred[n, :, c, pred.shape[-1] // 2], pred[n, :, c, -1]
        if calibrated:
            lo, hi = np.maximum(lo - q, 0), hi + q
        rows.append(pd.DataFrame({"time": hrs_f, "series": lab, "low": lo, "median": md, "high": hi,
                                  "actual": actual[n, :, c], "part": "forecast"}))
        rows.append(pd.DataFrame({"time": hrs_p, "series": lab, "actual": past[n, -48:, c], "part": "history"}))
    return pd.concat(rows)


def station_chart(f):
    base = alt.Chart(f).encode(x=alt.X("time:T", title=None))
    band = base.transform_filter("datum.part == 'forecast'").mark_area(opacity=0.25, color="#2F6DB5").encode(
        y=alt.Y("low:Q", title="Bikes per hour"), y2="high:Q")
    line = base.transform_filter("datum.part == 'forecast'").mark_line(color="#2F6DB5", strokeWidth=2.5).encode(
        y="median:Q")
    act = base.mark_line(color="black", strokeWidth=1, point=alt.OverlayMarkDef(size=12)).encode(
        y="actual:Q", tooltip=["time:T", "actual:Q", "median:Q", "low:Q", "high:Q"])
    now = alt.Chart(pd.DataFrame({"t": [times[origin]]})).mark_rule(strokeDash=[4, 4], color="grey").encode(x="t:T")
    return (band + line + act + now).properties(height=220, width=820).facet(
        row=alt.Row("series:N", title=None, sort=["Departures", "Arrivals"]))


with tab_station:
    default = int(stations["total_departures"].idxmax())
    n = st.selectbox("Station", range(len(names)), index=default, format_func=lambda i: names[i])
    f = station_frame(n, pred, actual, past, qhat[n])
    st.altair_chart(station_chart(f))
    fut = f[f.part == "forecast"]
    inside = ((fut.actual >= fut.low) & (fut.actual <= fut.high)).mean()
    m1, m2, m3 = st.columns(3)
    m1.metric("MAE at this station, next 24 h", f"{np.abs(fut['median'] - fut['actual']).mean():.2f} bikes/h")
    m2.metric("Hours inside the 10-90% band", f"{inside:.0%}")
    m3.metric("Predicted net flow, next 24 h",
              f"{(fut[fut.series == 'Arrivals']['median'].sum() - fut[fut.series == 'Departures']['median'].sum()):+.1f} bikes")
    st.caption("Black: what actually happened (last 48 h, then the next 24 h). Blue: median forecast and 10-90% band. "
               "Dashed line: the moment the forecast is issued.")

# ----------------------------------------------------------------------------- tab 3: compare
with tab_compare:
    channel = st.radio("Series", ["Departures", "Arrivals"], horizontal=True)
    c = 0 if channel == "Departures" else 1
    labels = [OURS, "PatchTST", "Seasonal naive (same hour last week)"]
    hrs = pd.date_range(times[origin], periods=OUT_LEN, freq="h")
    lines, rows = [], []
    for lab in labels:
        p, y, m, _ = forecast(origin, lab, holiday if lab == OURS else False)
        md = p[..., p.shape[-1] // 2]
        lines.append(pd.DataFrame({"time": hrs, "model": lab, "bikes": md[n, :, c]}))
        err = np.abs(md - y)[m > 0]
        rows.append({"Model": lab, "MAE, all stations, this 24 h": round(float(err.mean()), 3),
                     f"MAE at {names[n]}": round(float(np.abs(md[n, :, c] - y[n, :, c]).mean()), 3)})
    lines.append(pd.DataFrame({"time": hrs, "model": "Actual", "bikes": actual[n, :, c]}))
    lf = pd.concat(lines)
    ch = (alt.Chart(lf).mark_line(point=True).encode(
        x=alt.X("time:T", title=None), y=alt.Y("bikes:Q", title=f"{channel} per hour"),
        color=alt.Color("model:N", scale=alt.Scale(domain=labels + ["Actual"],
                                                     range=["#2F6DB5", "#E09F3E", "#9AA5B1", "black"]),
                        legend=alt.Legend(orient="top", title=None)))
        .properties(height=360, title=names[n]))
    st.altair_chart(ch, width="stretch")
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
    res = ROOT / "results" / "tables" / "main_results.csv"
    if res.exists():
        st.markdown("**Over the whole 2025 test year (3 seeds)**")
        st.dataframe(pd.read_csv(res)[["Model", "Test MAE (2025)", "Test RMSE", "Skill vs seas. week (test)"]],
                     hide_index=True, width="stretch")

# ----------------------------------------------------------------------------- tab 4: about
with tab_about:
    st.markdown("""
**Problem.** Bike-share stations run empty or full; operators rebalance them with trucks. We forecast
departures and arrivals at every station for each of the next 24 hours, with a 10-90% interval.

**Inputs.** The last 168 hours (one week) of departures and arrivals at all 629 stations, the observed weather
for those hours, and the calendar (hour, weekday, month, holiday) for the past week *and* the next 24 hours.
The model never sees future weather or future demand.

**Model (built from scratch in PyTorch, trained from random initialization):**
1. *RevIN* normalizes each station's week by its own mean and spread (undone at the output).
2. *Patching*: the 168 hours become 14 tokens of 12 hours each, plus 2 tokens for the forecast day.
3. *Embeddings*: learned hour / weekday / month / holiday and station embeddings, plus sinusoidal positions.
4. *Factorized attention*, 3 blocks: temporal attention over each station's tokens, then spatial attention
   across each station's 16 nearest stations with a learned distance penalty.
5. *Quantile head*: one linear layer outputs the 10th, 50th and 90th percentile for all 24 hours at once,
   trained with the pinball loss. Intervals are then calibrated on 2024 data (conformal prediction).
""")
    abl = ROOT / "results" / "tables" / "ablation.csv"
    if abl.exists():
        st.markdown("**Ablation ladder (2025 test MAE, 3 seeds)**")
        st.dataframe(pd.read_csv(abl), hide_index=True, width="stretch")
