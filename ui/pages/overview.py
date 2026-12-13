import streamlit as st
import pandas as pd
from config import TARGET
from data_loader import quality_report
from evaluation import residual_frame
from ui import state
from ui.components import page_header, kpi_row, note, pill, chart, empty_state
import visualization as V


def render():
    state.init()
    ss, df = st.session_state, st.session_state["df"]
    page_header("dashboard", "Executive overview", "Hourly bicycle-rental forecasting with a NumPy Echo State Network")
    q = quality_report(df)
    res = ss["result"]
    st.markdown(
        "<div class='glass' style='padding:1.3rem 1.5rem'><h3 style='margin:0 0 .4rem'>What this system does</h3>"
        "<p style='margin:0;max-width:75ch'>CycleSense predicts how many bicycles Capital Bikeshare (Washington DC) will rent in the "
        "<b>next hour</b>. A fixed random recurrent network, the <i>reservoir</i>, turns recent weather, calendar and rental history "
        "into rich states; only a linear readout is trained, with ridge regression.</p></div>", unsafe_allow_html=True)
    st.write("")
    prep = ss.get("result_prep") or state.get_prep()
    kpi_row([("Hourly records", f"{q['rows']:,}", f"{str(q['start'])[:10]} to {str(q['end'])[:10]}"),
             ("Input features", f"{prep.info['n_features']}", "after engineering, no leakage"),
             ("Target", TARGET, "total rentals per hour"),
             ("Model status", "Trained" if res else "Not trained", "open Training Studio" if not res else f"N = {res.cfg.reservoir_size} neurons", bool(res))])
    st.write("")
    c1, c2 = st.columns([1.1, 1])
    with c1:
        st.subheader("Evaluation metrics")
        if not res:
            empty_state("No trained model yet. Open <b>Training Studio</b> and press <b>Train ESN</b> to see real metrics here.")
        else:
            rows = {"Train": res.metrics["train"], "Validation": res.metrics["val"]}
            if ss["test_metrics"]:
                rows["Test (final)"] = ss["test_metrics"]
            t = pd.DataFrame(rows).T[["MAE", "RMSE", "R2", "MAPE (%)", "n"]]
            st.dataframe(t.style.format({"MAE": "{:.2f}", "RMSE": "{:.2f}", "R2": "{:.3f}", "MAPE (%)": "{:.1f}", "n": "{:,.0f}"}), width="stretch")
            if not ss["test_metrics"]:
                note("Test metrics are hidden until you run the one-time final test evaluation in Training Studio, so the test set stays untouched during tuning.")
    with c2:
        st.subheader("Training configuration")
        cfg = res.cfg if res else ss["cfg"]
        c = cfg.to_dict()
        st.dataframe(pd.DataFrame({"Parameter": list(c.keys()), "Value": [str(v) for v in c.values()]}), hide_index=True, width="stretch", height=300)
    st.subheader("Latest predictions")
    if res:
        p = ss["result_prep"]
        rf = residual_frame(p.frame.iloc[p.idx["val"]], res.pred[p.idx["val"]]).tail(8)
        rf = rf[["target_time", "actual", "predicted", "residual"]].assign(**{c: rf[c].round(1) for c in ["actual", "predicted", "residual"]})
        rf.columns = ["Predicted hour", "Observed rentals", "ESN prediction", "Error"]
        st.dataframe(rf, hide_index=True, width="stretch")
        note("The latest rows of the validation period. Test-period forecasts are available in Prediction Studio.")
    else:
        empty_state("Predictions appear here after training.")
    st.subheader("Dataset at a glance")
    chart(V.demand_timeline(df), "Real hourly rentals. Demand has a clear daily rhythm, a seasonal cycle and strong growth from 2011 to 2012.")
