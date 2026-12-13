"""Plotly / Matplotlib figures. Every figure is computed from the data or the trained model passed in."""
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from config import COLORS as C, WEATHER_LABELS, SEASON_LABELS, WEEKDAY_LABELS

FONT = "Geist, Inter, Segoe UI, sans-serif"


def style(fig, title, xt=None, yt=None, h=380, legend=True):
    fig.update_layout(
        title=dict(text=title, font=dict(size=15, color=C["text"], family=FONT), x=0.01),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", height=h,
        font=dict(color=C["muted"], family=FONT, size=12), margin=dict(l=55, r=20, t=55, b=50),
        showlegend=legend, legend=dict(bgcolor="rgba(0,0,0,0)", orientation="h", y=1.12, x=0.01),
        hoverlabel=dict(bgcolor="#0B0F10", bordercolor=C["teal"], font=dict(color=C["text"])),
        colorway=[C["teal"], C["emerald"], C["amber"], C["rose"], "#7DD3FC"])
    fig.update_xaxes(title=xt, gridcolor=C["grid"], zerolinecolor=C["grid"], linecolor=C["border"])
    fig.update_yaxes(title=yt, gridcolor=C["grid"], zerolinecolor=C["grid"], linecolor=C["border"])
    return fig


def _ts(df):
    return pd.to_datetime(df["dteday"]) + pd.to_timedelta(df["hr"], unit="h")


# ------------------------------------------------------------------ dataset / analytics
def demand_timeline(df):
    d = df.assign(t=_ts(df)).sort_values("t")
    daily = d.set_index("t")["cnt"].resample("D").mean()
    f = go.Figure()
    f.add_trace(go.Scattergl(x=d["t"], y=d["cnt"], mode="lines", name="Hourly rentals",
                             line=dict(color=C["teal"], width=0.7), opacity=0.55))
    f.add_trace(go.Scatter(x=daily.index, y=daily.values, name="Daily mean", line=dict(color=C["amber"], width=2)))
    f.update_xaxes(rangeslider=dict(visible=True, thickness=0.06))
    return style(f, "Hourly bicycle rentals, 2011–2012", "Time", "Rentals per hour (count)", 430)


def avg_by_hour(df):
    g = df.assign(day=np.where(df["workingday"] == 1, "Working day", "Non-working day")) \
          .groupby(["hr", "day"])["cnt"].mean().reset_index()
    f = px.line(g, x="hr", y="cnt", color="day", markers=True)
    return style(f, "Average rentals by hour of day", "Hour of day (0–23)", "Mean rentals per hour (count)")


def avg_by_weekday(df):
    g = df.groupby("weekday")["cnt"].mean().reindex(range(7))
    f = go.Figure(go.Bar(x=[WEEKDAY_LABELS[i] for i in g.index], y=g.values, marker_color=C["teal"]))
    return style(f, "Average rentals by weekday", "Day of week", "Mean rentals per hour (count)", legend=False)


def seasonal(df):
    g = df.assign(season=df["season"].map(SEASON_LABELS)).groupby(["hr", "season"])["cnt"].mean().reset_index()
    f = px.line(g, x="hr", y="cnt", color="season")
    return style(f, "Hourly demand profile by season", "Hour of day (0–23)", "Mean rentals per hour (count)")


def weather_box(df):
    f = go.Figure()
    for k, lab in WEATHER_LABELS.items():
        s = df.loc[df["weathersit"] == k, "cnt"]
        if len(s):
            f.add_trace(go.Box(y=s, name=f"{lab} (n={len(s):,})", boxmean=True))
    return style(f, "Rentals by weather situation", "Weather situation", "Rentals per hour (count)", legend=False)


def _binned_scatter(df, col, label, scale, unit):
    x = df[col] * scale
    bins = pd.cut(x, 20)
    m = df.groupby(bins, observed=True)["cnt"].mean()
    centers = [i.mid for i in m.index]
    f = go.Figure()
    f.add_trace(go.Scattergl(x=x, y=df["cnt"], mode="markers", name="Hours",
                             marker=dict(size=3, color=C["teal"], opacity=0.15)))
    f.add_trace(go.Scatter(x=centers, y=m.values, name="Mean per bin", line=dict(color=C["amber"], width=3)))
    return style(f, f"{label} vs rentals", f"{label} ({unit})", "Rentals per hour (count)")


def temp_scatter(df):
    return _binned_scatter(df, "temp", "Temperature", 41, "°C, de-normalised")


def hum_scatter(df):
    return _binned_scatter(df, "hum", "Humidity", 100, "%, de-normalised")


def workingday_box(df):
    f = go.Figure()
    for v, lab in [(1, "Working day"), (0, "Non-working day")]:
        f.add_trace(go.Violin(y=df.loc[df["workingday"] == v, "cnt"], name=lab, box_visible=True, meanline_visible=True))
    return style(f, "Working vs non-working day", "Day type", "Rentals per hour (count)", legend=False)


def monthly(df):
    g = df.groupby(["yr", "mnth"])["cnt"].sum().reset_index()
    g["Year"] = g["yr"].map({0: "2011", 1: "2012"})
    f = px.bar(g, x="mnth", y="cnt", color="Year", barmode="group")
    f.update_xaxes(dtick=1)
    return style(f, "Total monthly rentals", "Month (1–12)", "Total rentals (count)")


def target_hist(df):
    f = go.Figure(go.Histogram(x=df["cnt"], nbinsx=60, marker_color=C["teal"]))
    return style(f, "Distribution of hourly rentals (cnt)", "Rentals per hour (count)", "Number of hours", legend=False)


def corr_heatmap(df):
    cols = ["season", "yr", "mnth", "hr", "holiday", "weekday", "workingday", "weathersit", "temp", "atemp", "hum", "windspeed", "cnt"]
    c = df[cols].corr()
    f = go.Figure(go.Heatmap(z=c.values, x=cols, y=cols, zmin=-1, zmax=1, text=np.round(c.values, 2),
                             texttemplate="%{text}", textfont=dict(size=9),
                             colorscale=[[0, C["rose"]], [0.5, "#0B0F10"], [1, C["teal"]]], colorbar=dict(title="r")))
    f.update_yaxes(autorange="reversed")
    return style(f, "Pearson correlation (casual and registered excluded: leakage)", None, None, 520, False)


def missing_bar(df):
    m = df.isna().sum()
    f = go.Figure(go.Bar(x=m.index, y=m.values, marker_color=C["emerald"]))
    return style(f, "Missing values per column", "Column", "Missing cells (count)", 300, False)


def records_per_month(df):
    t = _ts(df).dt.to_period("M").astype(str).value_counts().sort_index()
    f = go.Figure(go.Bar(x=t.index, y=t.values, marker_color=C["teal"]))
    return style(f, "Dataset timeline: hourly records per month", "Month", "Records (count)", 320, False)


# ------------------------------------------------------------------ ESN visuals
def reservoir_heatmap(states, times=None, max_units=60):
    S = states[:, :max_units].T
    f = go.Figure(go.Heatmap(z=S, x=times, zmin=-1, zmax=1,
                             colorscale=[[0, C["rose"]], [0.5, "#080B0C"], [1, C["teal"]]], colorbar=dict(title="x")))
    return style(f, f"Reservoir states over time (first {S.shape[0]} neurons)", "Time step (hours)", "Reservoir neuron", 400, False)


def reservoir_traces(states, n=5):
    f = go.Figure()
    for i in range(min(n, states.shape[1])):
        f.add_trace(go.Scatter(y=states[:, i], name=f"neuron {i}", mode="lines"))
    return style(f, "Selected reservoir neuron activations", "Time step (hours)", "Activation x(t)", 320)


def eigen_plot(W, rho):
    ev = np.linalg.eigvals(W)
    fig, ax = plt.subplots(figsize=(4.4, 4.4), dpi=130)
    fig.patch.set_alpha(0); ax.set_facecolor("none")
    th = np.linspace(0, 2 * np.pi, 200)
    ax.plot(np.cos(th), np.sin(th), color=C["rose"], lw=1, ls="--", label="unit circle (|λ|=1)")
    ax.plot(rho * np.cos(th), rho * np.sin(th), color=C["amber"], lw=1, label=f"radius ρ={rho:.2f}")
    ax.scatter(ev.real, ev.imag, s=9, color=C["teal"], alpha=0.8, label="eigenvalues of W")
    lim = max(1.15, np.abs(ev).max() * 1.1)
    ax.set_xlim(-lim, lim); ax.set_ylim(-lim, lim); ax.set_aspect("equal")
    ax.set_xlabel("Real part", color=C["muted"]); ax.set_ylabel("Imaginary part", color=C["muted"])
    ax.set_title("Spectrum of the recurrent matrix W", color=C["text"], fontsize=10)
    ax.tick_params(colors=C["muted"], labelsize=7)
    for s in ax.spines.values(): s.set_color("#2A3231")
    ax.legend(fontsize=6, facecolor="none", edgecolor="#2A3231", labelcolor=C["muted"], loc="lower right")
    return fig


def esp_convergence(dist, rho):
    f = go.Figure(go.Scatter(y=dist, mode="lines", line=dict(color=C["teal"], width=2)))
    f.update_yaxes(type="log")
    return style(f, f"Echo State Property test (ρ={rho:.2f}): distance between two reservoir trajectories",
                 "Time step", "‖x_A(t) − x_B(t)‖ (log scale)", 330, False)


def weights_heatmap(W, title):
    f = go.Figure(go.Heatmap(z=W, colorscale=[[0, C["rose"]], [0.5, "#080B0C"], [1, C["teal"]]], zmid=0))
    f.update_yaxes(autorange="reversed")
    return style(f, title, "Column index", "Row index", 340, False)


# ------------------------------------------------------------------ evaluation
def actual_vs_pred(rf, title, n=336):
    r = rf.iloc[:n]
    f = go.Figure()
    f.add_trace(go.Scatter(x=r["target_time"], y=r["actual"], name="Actual", line=dict(color=C["text"], width=1.6)))
    f.add_trace(go.Scatter(x=r["target_time"], y=r["predicted"], name="ESN prediction", line=dict(color=C["teal"], width=2)))
    return style(f, title, "Predicted hour", "Rentals per hour (count)", 400)


def scatter_pred(rf):
    m = float(max(rf["actual"].max(), rf["predicted"].max()))
    f = go.Figure()
    f.add_trace(go.Scattergl(x=rf["actual"], y=rf["predicted"], mode="markers", marker=dict(size=4, color=C["teal"], opacity=0.35), name="Hours"))
    f.add_trace(go.Scatter(x=[0, m], y=[0, m], mode="lines", line=dict(color=C["amber"], dash="dash"), name="Perfect prediction"))
    return style(f, "Predicted vs actual", "Actual rentals (count)", "Predicted rentals (count)")


def residual_hist(rf):
    f = go.Figure(go.Histogram(x=rf["residual"], nbinsx=60, marker_color=C["emerald"]))
    f.add_vline(x=0, line_color=C["amber"], line_dash="dash")
    return style(f, "Residual distribution (actual − predicted)", "Residual (rentals)", "Number of hours", legend=False)


def residual_time(rf):
    f = go.Figure(go.Scattergl(x=rf["target_time"], y=rf["residual"], mode="markers", marker=dict(size=3, color=C["teal"], opacity=0.5)))
    f.add_hline(y=0, line_color=C["amber"], line_dash="dash")
    return style(f, "Residuals over time", "Time", "Residual (rentals)", legend=False)


def error_by_hour(rf):
    g = rf.groupby("hour")["abs_error"].mean()
    f = go.Figure(go.Bar(x=g.index, y=g.values, marker_color=C["teal"]))
    return style(f, "Mean absolute error by hour of day", "Hour of day (0–23)", "MAE (rentals)", legend=False)


def metric_bars(mt: dict, key="RMSE"):
    names = list(mt.keys())
    f = go.Figure(go.Bar(x=[n.title() for n in names], y=[mt[n][key] for n in names],
                         marker_color=[C["teal"], C["emerald"], C["amber"]][:len(names)],
                         text=[f"{mt[n][key]:.2f}" for n in names], textposition="outside"))
    return style(f, f"{key} by data split", "Split", f"{key} (rentals)" if key != "R2" else "R²", 330, False)


def history_with_prediction(hist: pd.DataFrame, t_pred, y_pred, y_true=None):
    f = go.Figure()
    f.add_trace(go.Scatter(x=hist["timestamp"], y=hist["cnt"], name="Historical demand", line=dict(color=C["muted"], width=2), mode="lines+markers", marker=dict(size=4)))
    f.add_trace(go.Scatter(x=[t_pred], y=[y_pred], name="ESN prediction", mode="markers", marker=dict(size=14, color=C["teal"], symbol="diamond")))
    if y_true is not None:
        f.add_trace(go.Scatter(x=[t_pred], y=[y_true], name="Observed (hold-out)", mode="markers", marker=dict(size=11, color=C["amber"], symbol="circle-open", line=dict(width=2))))
    return style(f, "Recent demand and next-hour forecast", "Time", "Rentals per hour (count)", 380)
