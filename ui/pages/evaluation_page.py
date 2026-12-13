import pandas as pd
import streamlit as st
from evaluation import residual_frame
from training import final_test_evaluation
from ui import state
from ui.components import page_header, kpi_row, note, chart, empty_state
import visualization as V


def render():
    state.init()
    ss = st.session_state
    page_header("activity", "Model evaluation", "Regression metrics from the trained ESN, computed on real predictions")
    res = ss["result"]
    if not res:
        empty_state("No trained model. Train one in <b>Training Studio</b> to see evaluation results."); return
    prep = ss["result_prep"]
    note("Regression task: MAE, RMSE, R² and MAPE are reported; classification accuracy does not apply. MAPE skips hours with fewer than 1 rental to avoid division by zero.")
    if ss["test_metrics"] is None:
        st.info("Test metrics are not computed yet. Hyper-parameters are chosen on validation data first.")
        if st.button("Run final test evaluation"):
            ss["test_metrics"] = final_test_evaluation(res, prep); st.rerun()
    allm = {"train": res.metrics["train"], "val": res.metrics["val"]}
    if ss["test_metrics"] is not None:
        allm["test"] = ss["test_metrics"]
    tab = pd.DataFrame(allm).T[["MAE", "RMSE", "R2", "MAPE (%)", "n"]]
    st.dataframe(tab.style.format({"MAE": "{:.2f}", "RMSE": "{:.2f}", "R2": "{:.3f}", "MAPE (%)": "{:.1f}", "n": "{:,.0f}"}), width="stretch")
    c1, c2 = st.columns(2)
    with c1: chart(V.metric_bars(allm, "RMSE"), "RMSE per split. Training excludes the washout rows.", key="m1")
    with c2: chart(V.metric_bars(allm, "R2"), "R² per split (share of variance explained).", key="m2")
    opts = ["Validation"] + (["Test"] if ss["test_metrics"] is not None else []) + ["Training"]
    split = st.radio("Analyse split", opts, horizontal=True)
    key = {"Validation": "val", "Test": "test", "Training": "train"}[split]
    s = prep.idx[key]
    a = s.start + (res.cfg.washout if key == "train" else 0)
    rf = residual_frame(prep.frame.iloc[a:s.stop], res.pred[a:s.stop])
    m = allm[key]
    kpi_row([("MAE", f"{m['MAE']:.2f}", "rentals / hour", True), ("RMSE", f"{m['RMSE']:.2f}", "rentals / hour"), ("R²", f"{m['R2']:.3f}", ""), ("MAPE", f"{m['MAPE (%)']:.1f}%", "hours with cnt ≥ 1")])
    st.write("")
    chart(V.actual_vs_pred(rf, f"Actual vs predicted, first 14 days of {split.lower()} period"), "The ESN follows the daily double peak. Peak heights are the hardest part.", key="avp")
    c1, c2 = st.columns(2)
    with c1: chart(V.scatter_pred(rf), "Points on the dashed line are perfect predictions.", key="sp")
    with c2: chart(V.residual_hist(rf), "Residual = actual − predicted. Centred near zero means little systematic bias.", key="rh")
    chart(V.residual_time(rf), "Clusters of large residuals mark unusual periods (storms, events, holidays).", key="rt")
    st.subheader("Error analysis")
    c1, c2 = st.columns(2)
    with c1: chart(V.error_by_hour(rf), "Absolute errors are largest in rush hours, where demand is highest.", key="eh")
    with c2:
        wk = rf.groupby("weekday")["abs_error"].mean().rename("MAE").reset_index()
        wk["weekday"] = wk["weekday"].map({0: "Sun", 1: "Mon", 2: "Tue", 3: "Wed", 4: "Thu", 5: "Fri", 6: "Sat"})
        st.dataframe(wk.round(2), hide_index=True, width="stretch")
        st.write(f"Bias (mean residual): **{rf['residual'].mean():+.2f}** · residual std: **{rf['residual'].std():.2f}** · 95th percentile |error|: **{rf['abs_error'].quantile(.95):.1f}**")
    st.markdown("**Largest errors**")
    st.dataframe(rf.sort_values("abs_error", ascending=False).head(10)[["target_time", "actual", "predicted", "residual"]].round({"actual": 1, "predicted": 1, "residual": 1}), hide_index=True, width="stretch")
