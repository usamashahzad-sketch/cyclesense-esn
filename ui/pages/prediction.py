import numpy as np
import pandas as pd
import streamlit as st
from config import EXPORT_DIR, WEATHER_LABELS
from ui import state
from ui.components import page_header, kpi_row, note, chart, empty_state
import visualization as V


def render():
    state.init()
    ss = st.session_state
    page_header("target", "Prediction studio", "Forecast the next hour from a historical window")
    res = ss["result"]
    if not res:
        empty_state("Train an ESN in <b>Training Studio</b> first. This page then predicts from the trained model."); return
    prep = ss["result_prep"]; fr = prep.frame; names = prep.names
    note("These are <b>historical back-tests</b>: the chosen hour's data is replayed and the ESN forecasts the following hour, which is then compared with what really happened. It is not a live bicycle reservation or real-time forecast.")
    c1, c2, c3 = st.columns([1, 1, 1])
    split = c1.selectbox("Period", ["Validation", "Test (held-out)"])
    s = prep.idx["val" if split == "Validation" else "test"]
    ts = fr["timestamp"].iloc[s]
    day = c2.date_input("Day of the current hour", ts.iloc[0].date(), min_value=ts.iloc[0].date(), max_value=ts.iloc[-1].date())
    avail = fr.iloc[s][fr.iloc[s]["timestamp"].dt.date == day]
    if avail.empty:
        st.warning("No records on that day in this period."); return
    hr = c3.selectbox("Hour of day", list(avail["timestamp"].dt.hour), index=min(8, len(avail) - 1))
    i = int(avail.index[avail["timestamp"].dt.hour == hr][0])
    win = st.slider("Historical window shown (hours)", 12, 168, 48, 12)

    t_now, t_pred = fr["timestamp"].iloc[i], fr["target_time"].iloc[i]
    y_hat, y_true = float(res.pred[i]), float(fr["target"].iloc[i])
    kpi_row([("Current hour (input)", t_now.strftime("%a %d %b %Y, %H:00"), "last observed hour"),
             ("Predicted hour", t_pred.strftime("%a %d %b %Y, %H:00"), "forecast target", True),
             ("Predicted rentals", f"{y_hat:.0f}", "bicycles in that hour", True),
             ("Observed (hold-out)", f"{y_true:.0f}", f"error {y_true - y_hat:+.0f}")])
    st.write("")
    h = fr.iloc[max(0, i - win + 1): i + 1]
    chart(V.history_with_prediction(pd.DataFrame({"timestamp": h["timestamp"], "cnt": h["cnt"]}), t_pred, y_hat, y_true),
          "Grey: rentals in the history window. Teal diamond: ESN forecast. Orange ring: what actually happened in the next hour.")

    with st.expander("Inspect input features u(t)", expanded=False):
        raw = fr[names].iloc[i]
        st.dataframe(pd.DataFrame({"Feature": names, "Raw value": raw.values.round(4), "Scaled input (−1…1)": prep.X[i].round(4)}),
                     hide_index=True, width="stretch", height=380)
        note("The scaler was fitted on the training period only. cnt_lagK is the rental count K hours before the current hour.")

    st.subheader("What-if: change the current weather")
    note("Re-computes the reservoir state for the selected hour with modified weather (everything before it stays real) and predicts again. A sensitivity probe of the model, not new data.")
    cur = fr.iloc[i]
    w1, w2, w3, w4, w5 = st.columns(5)
    temp = w1.slider("temp (norm.)", 0.0, 1.0, float(cur["temp"]), 0.01)
    hum = w2.slider("hum (norm.)", 0.0, 1.0, float(cur["hum"]), 0.01)
    wind = w3.slider("windspeed (norm.)", 0.0, 1.0, float(cur["windspeed"]), 0.01)
    wx = w4.selectbox("Weather", list(WEATHER_LABELS), index=int(cur["weathersit"]) - 1, format_func=lambda k: WEATHER_LABELS[k])
    wd = w5.selectbox("Working day", [1, 0], index=0 if cur["workingday"] == 1 else 1, format_func=lambda k: "Yes" if k else "No")
    raw_row = fr[names].iloc[i].copy()
    raw_row["temp"], raw_row["atemp"] = temp, float(np.clip(cur["atemp"] + (temp - cur["temp"]), 0, 1))
    raw_row["hum"], raw_row["windspeed"], raw_row["weathersit"], raw_row["workingday"] = hum, wind, wx, wd
    u_new = prep.x_scaler.transform(raw_row.to_numpy(float).reshape(1, -1))[0]
    x_prev = res.states[i - 1] if i > 0 else np.zeros(res.model.N)
    x_new = res.model.step(x_prev, u_new)
    z = np.concatenate([[1.0], u_new, x_new])
    y_wi = max(0.0, float(prep.y_scaler.inverse_transform((res.model.W_out @ z).reshape(1, -1))[0, 0]))
    kpi_row([("Baseline prediction", f"{y_hat:.0f}", "real inputs"), ("What-if prediction", f"{y_wi:.0f}", "modified weather", True), ("Change", f"{y_wi - y_hat:+.0f}", "bicycles")])

    st.subheader("Export predictions")
    n = st.slider("Number of consecutive hours to export", 24, 720, 168, 24)
    j = min(i + n, s.stop)
    out = pd.DataFrame({"input_hour": fr["timestamp"].iloc[i:j].values, "predicted_hour": fr["target_time"].iloc[i:j].values,
                        "predicted_rentals": np.round(res.pred[i:j], 2), "observed_rentals": fr["target"].iloc[i:j].values})
    out["error"] = out["observed_rentals"] - out["predicted_rentals"]
    st.dataframe(out.head(24), hide_index=True, width="stretch")
    b1, b2 = st.columns(2)
    b1.download_button("Download CSV", out.to_csv(index=False).encode(), "cyclesense_predictions.csv", "text/csv", width="stretch")
    if b2.button("Save CSV to exports/ folder", width="stretch"):
        EXPORT_DIR.mkdir(exist_ok=True); p = EXPORT_DIR / "cyclesense_predictions.csv"; out.to_csv(p, index=False)
        st.success(f"Saved {len(out)} rows to {p}")
