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
from src.evaluate import station_groups  # noqa: E402
from src.train import Windows, build_model  # noqa: E402

st.set_page_config(page_title="Bikeshare demand forecast", layout="wide")


def stretch(fn, *args, **kwargs):
    """Full-width element on any Streamlit version (old: use_container_width, new: width='stretch')."""
    try:
        return fn(*args, width="stretch", **kwargs)
    except TypeError:
        return fn(*args, use_container_width=True, **kwargs)
CKPT = ROOT / "app" / "checkpoints"
MODEL_FILES = {"Ours (spatiotemporal transformer)": ("configs/st5_quantile.yaml", "st5_quantile"),
               "PatchTST": ("configs/patchtst.yaml", "patchtst")}
ACTUAL = "#F28E2B"   # actual values: orange reads on both light and dark backgrounds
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

tab_map, tab_station, tab_dock, tab_compare, tab_about = st.tabs(
    ["System map", "Station forecast", "Dock details", "Compare models", "How it works"])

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
    cols = {"name": "Station", "predicted_net": "Predicted net", "actual_net": "Actual net",
            "predicted_departures": "Bikes out", "predicted_arrivals": "Bikes in"}
    a.markdown("**Most likely to run empty**")
    stretch(a.dataframe, df.nsmallest(10, "predicted_net")[list(cols)].rename(columns=cols), hide_index=True)
    b.markdown("**Most likely to fill up**")
    stretch(b.dataframe, df.nlargest(10, "predicted_net")[list(cols)].rename(columns=cols), hide_index=True)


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
    act = base.mark_line(color=ACTUAL, strokeWidth=1.5, point=alt.OverlayMarkDef(size=14, color=ACTUAL)).encode(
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
    st.caption("Orange: what actually happened (last 48 h, then the next 24 h). Blue: median forecast and 10-90% band. "
               "Dashed line: the moment the forecast is issued.")

# ----------------------------------------------------------------------------- tab: dock details
@st.cache_data(show_spinner=False)
def dock_history(n):
    """Hourly profile (2025, weekday vs weekend) and monthly totals 2021-2025 for one station."""
    t = pd.DatetimeIndex(times)
    d = ds.demand[n].astype(np.float32)                      # (T, 2)
    ok = ds.valid[n] > 0
    h = pd.DataFrame({"time": t, "Departures": d[:, 0], "Arrivals": d[:, 1], "ok": ok})
    recent = h[(h.time.dt.year == 2025) & h.ok]
    recent = recent.assign(day=np.where(recent.time.dt.weekday < 5, "Weekday", "Weekend"),
                           hour=recent.time.dt.hour)
    prof = (recent.groupby(["day", "hour"])[["Departures", "Arrivals"]].mean().reset_index()
            .melt(["day", "hour"], var_name="series", value_name="bikes"))
    monthly = (h.set_index("time")[["Departures", "Arrivals"]].resample("MS").sum().reset_index()
               .melt("time", var_name="series", value_name="bikes"))
    return prof, monthly


with tab_dock:
    models_all, _ = load_models()
    rank = stations["total_departures"].rank(ascending=False, method="min").astype(int)
    busy = station_groups(ds)["busy"]
    dflt = int(stations["total_departures"].idxmax())
    d = st.selectbox("Choose a dock", range(len(names)), index=dflt, key="dock",
                     format_func=lambda i: f"{names[i]}  (#{stations.station_id[i]})")
    row = stations.iloc[d]

    st.subheader(row["name"])
    i1, i2, i3, i4 = st.columns(4)
    i1.metric("Station ID", str(row["station_id"]))
    i2.metric("Rank by trips (of 629)", f"#{rank[d]}")
    i3.metric("Group", "Busy" if busy[d] else "Quiet")
    i4.metric("Open hours in data", f"{row['active_frac']:.0%}")
    j1, j2, j3, j4 = st.columns(4)
    j1.metric("Total departures 2021-25", f"{int(row['total_departures']):,}")
    j2.metric("Total arrivals 2021-25", f"{int(row['total_arrivals']):,}")
    j3.metric("First seen", str(row["first_seen"]))
    j4.metric("Last seen", str(row["last_seen"]))
    st.caption(f"Location: {row['lat']:.5f}, {row['lng']:.5f}. Avg departures per hour in training "
               f"(2021-23): {ds.demand_mean[d, 0]:.2f}. Busy = above the median station.")

    # --- forecast summary for the selected time
    st.markdown(f"**Next 24 h from {times[origin]:%a %b %d %Y, %H:%M}** (our model, median)")
    medd = pred[d, :, :, pred.shape[-1] // 2]
    out_, in_ = medd[:, 0].sum(), medd[:, 1].sum()
    net = in_ - out_
    peak = int(medd[:, 0].argmax())
    status_d = "Draining" if net <= -3 else ("Filling" if net >= 3 else "Balanced")
    f1, f2, f3, f4 = st.columns(4)
    f1.metric("Bikes out (forecast)", f"{out_:.0f}")
    f2.metric("Bikes in (forecast)", f"{in_:.0f}")
    f3.metric("Net flow (forecast)", f"{net:+.1f}  {status_d}")
    f4.metric("Busiest hour (departures)", f"{times[origin + peak]:%H:00}")
    st.caption(f"What actually happened: {actual[d, :, 0].sum():.0f} out, {actual[d, :, 1].sum():.0f} in, "
               f"net {actual[d, :, 1].sum() - actual[d, :, 0].sum():+.0f}. "
               f"Peak forecast: {medd[peak, 0]:.1f} departures at {times[origin + peak]:%H:00}.")
    st.caption(f"Conformal widening for this dock: {qhat[d]:+.3f} bikes/h on each side of the 10-90% band "
               "(learned on 2024; negative means the raw band was already wide enough).")

    # --- typical patterns
    prof, monthly = dock_history(d)
    g1, g2 = st.columns(2)
    pc = (alt.Chart(prof).mark_line(point=True).encode(
        x=alt.X("hour:O", title="Hour of day"), y=alt.Y("bikes:Q", title="Avg bikes per hour"),
        color=alt.Color("series:N", scale=alt.Scale(domain=["Departures", "Arrivals"], range=["#2F6DB5", ACTUAL]),
                        legend=alt.Legend(orient="top", title=None)),
        strokeDash=alt.StrokeDash("day:N", sort=["Weekday", "Weekend"], legend=None),
        tooltip=["day", "hour", "series", alt.Tooltip("bikes:Q", format=".2f")])
        .properties(height=280, title="Typical day in 2025 (solid = weekday, dashed = weekend)"))
    stretch(g1.altair_chart, pc)
    mc = (alt.Chart(monthly).mark_line().encode(
        x=alt.X("time:T", title=None), y=alt.Y("bikes:Q", title="Trips per month"),
        color=alt.Color("series:N", scale=alt.Scale(domain=["Departures", "Arrivals"], range=["#2F6DB5", ACTUAL]),
                        legend=alt.Legend(orient="top", title=None)),
        strokeDash=alt.StrokeDash("series:N", sort=["Departures", "Arrivals"], legend=None),
        tooltip=[alt.Tooltip("time:T", format="%b %Y"), "series", "bikes:Q"])
        .properties(height=280, title="Monthly trips 2021-2025"))
    stretch(g2.altair_chart, mc)

    # --- the neighbours the spatial attention looks at
    m = models_all[OURS]
    if hasattr(m, "nb_idx"):
        nb = m.nb_idx[d].numpy()
        dist = m.nb_dist[d].numpy()
        nbt = pd.DataFrame({"Station": [names[i] for i in nb], "Distance (km)": dist.round(2),
                            "Net 24 h": [round(float(pred[i, :, 1, pred.shape[-1] // 2].sum()
                                                                     - pred[i, :, 0, pred.shape[-1] // 2].sum()), 1)
                                                         for i in nb]})
        nbt = nbt[nb != d]
        st.markdown(f"**The {len(nbt)} nearest docks** our model's spatial attention uses for this station")
        st.caption("Net 24 h = forecast arrivals minus departures at each neighbour. Neighbours that drain at "
                   "the same time often point to a shared commute pattern.")
        h1, h2 = st.columns([3, 2])
        mp = stations[["name", "lat", "lng"]].assign(role="Other docks")
        mp.loc[nb, "role"] = "Neighbour"
        mp.loc[d, "role"] = "Selected"
        mp["z"] = mp.role.map({"Other docks": 0, "Neighbour": 1, "Selected": 2})
        pad = max(dist.max() / 111 * 1.6, 0.004)
        box = mp[(mp.lat.between(row.lat - pad, row.lat + pad)) & (mp.lng.between(row.lng - pad * 1.3, row.lng + pad * 1.3))]
        roles = ["Selected", "Neighbour", "Other docks"]
        nm = (alt.Chart(box).mark_circle(stroke="white", strokeWidth=0.4).encode(
            longitude="lng:Q", latitude="lat:Q",
            color=alt.Color("role:N", scale=alt.Scale(domain=roles, range=[ACTUAL, "#2F6DB5", "#9AA5B1"]),
                            legend=alt.Legend(orient="top", title=None)),
            size=alt.Size("role:N", scale=alt.Scale(domain=roles, range=[300, 120, 30]), legend=None),
            order=alt.Order("z:Q"),
            tooltip=["name", "role"])
            .project(type="mercator").properties(height=380, width=520))
        h1.altair_chart(nm)
        stretch(h2.dataframe, nbt, hide_index=True)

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
                                                     range=["#2F6DB5", "#A06CD5", "#9AA5B1", ACTUAL]),
                        legend=alt.Legend(orient="top", title=None)))
        .properties(height=360, title=names[n]))
    stretch(st.altair_chart, ch)
    stretch(st.dataframe, pd.DataFrame(rows), hide_index=True)
    res = ROOT / "results" / "tables" / "main_results.csv"
    if res.exists():
        st.markdown("**Over the whole 2025 test year (3 seeds)**")
        stretch(st.dataframe, pd.read_csv(res)[["Model", "Test MAE (2025)", "Test RMSE", "Skill vs seas. week (test)"]],
                     hide_index=True)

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
        stretch(st.dataframe, pd.read_csv(abl), hide_index=True)
