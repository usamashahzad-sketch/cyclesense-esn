import time
import numpy as np
import pandas as pd
import streamlit as st
from config import ESNConfig, MODEL_DIR
from training import (train_esn, final_test_evaluation, tune_on_validation, sweep_parameter, save_model, load_model)
from preprocessing import prepare
from ui import state
from ui.components import page_header, note, chart, kpi_row, pill
import visualization as V
import plotly.express as px


def _cfg_from_widgets(c0: ESNConfig) -> ESNConfig:
    with st.container(key="card_cfg"):
        st.markdown("**ESN configuration**")
        a, b, c = st.columns(3)
        N = a.number_input("Reservoir size N", 20, 2000, c0.reservoir_size, 50, help="Number of reservoir neurons")
        rho = a.slider("Spectral radius ρ", 0.05, 1.5, c0.spectral_radius, 0.05)
        isc = a.slider("Input scaling", 0.05, 2.0, c0.input_scaling, 0.05)
        sp_ = b.slider("Sparsity (fraction of zeros in W)", 0.0, 0.99, c0.sparsity, 0.01)
        leak = b.slider("Leaking rate", 0.05, 1.0, c0.leaking_rate, 0.05, help="1.0 = standard ESN")
        lam = b.select_slider("Ridge λ", [1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0], c0.ridge_lambda)
        wash = c.number_input("Washout (steps)", 0, 1000, c0.washout, 10)
        L = c.slider("Historical sequence length L (hours)", 1, 72, c0.seq_len)
        seed = c.number_input("Random seed", 0, 99999, c0.seed, 1)
        nxt = c.toggle("Use next-hour calendar encoding", c0.use_next_calendar, help="Hour/weekday/month of the hour being predicted; known in advance, so no leakage.")
    return ESNConfig(int(N), rho, isc, sp_, leak, float(lam), int(wash), int(seed), int(L), c0.bias_scaling, bool(nxt))


def render():
    state.init()
    ss = st.session_state
    page_header("sliders", "Model training studio", "Fix a random reservoir, then fit only the readout")
    note("An ESN has <b>no epochs and no loss curve</b>. Training = (1) run the reservoir once over the data to collect states, (2) solve one regularised linear system for W_out. The time breakdown below is measured, not simulated.")
    cfg = _cfg_from_widgets(ss["cfg"])
    prep = prepare(ss["df"], cfg.seq_len, cfg.use_next_calendar) if (ss.get("tmp_key") != (cfg.seq_len, cfg.use_next_calendar, id(ss["df"]))) else ss["tmp_prep"]
    ss["tmp_prep"], ss["tmp_key"] = prep, (cfg.seq_len, cfg.use_next_calendar, id(ss["df"]))
    n_tr = prep.idx["train"].stop
    if cfg.washout >= n_tr:
        st.error("Washout must be smaller than the number of training samples."); return
    d = prep.X.shape[1]
    st.caption(f"Samples {prep.info['n_samples']:,} · train {prep.info['train_n']:,} / validation {prep.info['val_n']:,} / test {prep.info['test_n']:,} (chronological) · "
               f"d = {d} inputs · readout size = 1 + d + N = {1 + d + cfg.reservoir_size}")
    b1, b2, b3 = st.columns([1, 1, 1])
    go = b1.button("Train ESN", type="primary", width="stretch")
    tune = b2.button("Tune on validation (random search)", width="stretch")
    sweep = b3.button("Sweep spectral radius", width="stretch")
    if go:
        bar = st.progress(0.0, text="Starting")
        res = train_esn(prep, cfg, progress=lambda p, t: bar.progress(p, text=t))
        bar.empty()
        ss.update(result=res, result_prep=prep, cfg=cfg, test_metrics=None)
        st.success(f"Trained in {res.seconds['total']:.2f} s. Only W_out was learned; W_in, W and b stayed fixed.")
    if tune:
        bar = st.progress(0.0, text="Tuning")
        ss["tuning"] = tune_on_validation(prep, cfg, trials=12, progress=lambda p, t: bar.progress(p, text=t))
        bar.empty()
    if sweep:
        with st.spinner("Training one ESN per ρ value…"):
            ss["sweep"] = sweep_parameter(prep, cfg, "spectral_radius", [0.1, 0.3, 0.5, 0.7, 0.9, 1.0, 1.1, 1.3])
    res = ss["result"]
    if ss.get("tuning") is not None:
        st.subheader("Validation search")
        st.dataframe(ss["tuning"].style.format({"val_RMSE": "{:.2f}", "val_MAE": "{:.2f}", "val_R2": "{:.3f}"}), hide_index=True, width="stretch")
        best = ss["tuning"].iloc[0]
        st.caption("Ranked by validation RMSE only. The test set is not used here.")
        if st.button("Apply best configuration to the sliders"):
            c = ss["cfg"]; c.spectral_radius, c.input_scaling, c.leaking_rate, c.ridge_lambda = float(best.spectral_radius), float(best.input_scaling), float(best.leaking_rate), float(best.ridge_lambda)
            ss["cfg"] = c
            st.rerun()
    if ss.get("sweep") is not None:
        sw = ss["sweep"]
        fig = px.line(sw, x="spectral_radius", y=["train_RMSE", "val_RMSE"], markers=True)
        chart(V.style(fig, "Effect of spectral radius on ESN error", "Spectral radius ρ", "RMSE (rentals)"), "Each point is a separately trained ESN with the other settings fixed. Real measurements, not a training curve.")
    if not res:
        return
    st.subheader("Training result")
    r, v = res.metrics["train"], res.metrics["val"]
    kpi_row([("Validation RMSE", f"{v['RMSE']:.2f}", "rentals per hour", True), ("Validation MAE", f"{v['MAE']:.2f}", "rentals per hour"),
             ("Validation R²", f"{v['R2']:.3f}", "1 = perfect"), (("Training time", f"{res.seconds['total']:.2f} s", f"states {res.seconds['states']:.2f} s · readout {res.seconds['readout']:.2f} s") if res.seconds["total"] > 0 else ("Training time", "n/a", "model was loaded from disk"))])
    st.write("")
    c1, c2 = st.columns(2)
    with c1:
        st.dataframe(pd.DataFrame({"Train": r, "Validation": v}).T[["MAE", "RMSE", "R2", "MAPE (%)", "n"]]
                     .style.format({"MAE": "{:.2f}", "RMSE": "{:.2f}", "R2": "{:.3f}", "MAPE (%)": "{:.1f}", "n": "{:,.0f}"}), width="stretch")
        st.caption(f"Reservoir {res.cfg.reservoir_size} neurons · measured spectral radius {res.spectral_radius:.3f} · sparsity {res.cfg.sparsity} · λ = {res.cfg.ridge_lambda:g} · washout {res.cfg.washout} · seed {res.cfg.seed}")
    with c2:
        chart(V.metric_bars({"train": r, "val": v}, "RMSE"), "Large gap between train and validation = over-fitting; raise λ or lower N.")

    st.subheader("Final test evaluation")
    st.caption("Do this once, after choosing hyper-parameters on validation data.")
    if ss["test_metrics"] is None:
        if st.button("Run final test evaluation"):
            ss["test_metrics"] = final_test_evaluation(res, ss["result_prep"]); st.rerun()
    else:
        t = ss["test_metrics"]
        kpi_row([("Test RMSE", f"{t['RMSE']:.2f}", "", True), ("Test MAE", f"{t['MAE']:.2f}", ""), ("Test R²", f"{t['R2']:.3f}", ""), ("Test MAPE", f"{t['MAPE (%)']:.1f}%", "hours with cnt ≥ 1")])

    st.subheader("Save and load")
    c1, c2 = st.columns(2)
    with c1:
        name = st.text_input("Model name", "cyclesense_esn")
        if st.button("Save trained model"):
            p = save_model(res, ss["result_prep"], name.strip() or "cyclesense_esn")
            st.success(f"Saved to {p}")
    with c2:
        files = sorted(MODEL_DIR.glob("*.npz"))
        pick = st.selectbox("Saved models", [f.name for f in files] or ["(none yet)"])
        if files and st.button("Load selected model"):
            res2, prep2 = load_model(MODEL_DIR / pick, ss["df"])
            ss.update(result=res2, result_prep=prep2, cfg=res2.cfg, test_metrics=None)
            st.success("Model restored with its saved scalers; predictions reproduce exactly."); st.rerun()
