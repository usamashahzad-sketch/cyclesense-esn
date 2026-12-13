import streamlit as st
from mathematical_explanations import VIVA
from ui import state
from ui.components import page_header


def render():
    state.init()
    ss = st.session_state
    page_header("book", "Project documentation", "CycleSense ESN: report-style summary for your ANN course")
    prep = ss.get("result_prep") or state.get_prep()
    res = ss["result"]
    st.markdown("""
## Problem statement
Bike-sharing operators must have bicycles at the right stations at the right time. Demand changes with the hour, weekday, season and weather. The task is to predict the number of rentals in the **next hour** from the current conditions and recent rental history.

## Objectives
- Build a genuine Echo State Network (reservoir computing) from scratch with NumPy.
- Train only the readout with ridge regression, with no back-propagation and no epochs.
- Follow a leakage-free, chronological experimental protocol.
- Make the mathematics inspectable and verifiable.

## Dataset
UCI Bike Sharing Dataset, `hour.csv`: 17,379 hourly rows, 17 columns, 2011–2012, Capital Bikeshare (Washington DC). Target `cnt`. `casual` and `registered` are removed because `cnt = casual + registered`; `instant` is an identifier; `dteday` is parsed with `hr` into a timestamp.

## Architecture
Input u(t) → fixed random W_in → reservoir x(t) with fixed sparse recurrent W (spectral radius ρ) → trained W_out on [1; u(t); x(t)] → predicted next-hour rentals. See the Architecture Lab.

## Methodology
1. Parse timestamps, sort chronologically, check missing values and duplicates.
2. Encode hour, weekday and month as sine/cosine pairs; add the same encodings of the hour being predicted (calendar is known in advance).
3. Add lagged rental counts `cnt_lag0…cnt_lag(L−1)` (past only). Target is `cnt` of the next row.
4. Split chronologically 70 % / 15 % / 15 %. Fit the input scaler (min-max to [−1, 1]) and target scaler (standardisation) on training rows only.
5. Run the reservoir once over the sequence, discard the washout, fit the ridge readout on training states.
6. Choose hyper-parameters on validation error. Evaluate the test set once.

## Mathematical foundation
Reservoir update, readout, ridge solution, spectral-radius scaling and the Echo State Property are derived with dimensions and code locations in the **Mathematical Lab**.

## Implementation
| File | Role |
|---|---|
| `esn_model.py` | ESN equations, spectral scaling, sparse reservoir, ridge readout, save/load |
| `preprocessing.py` | timestamps, cyclic encoding, lags, split, scaling |
| `training.py` | train, validation search, sweeps, final test evaluation, persistence |
| `evaluation.py` | MAE, RMSE, R², MAPE, residuals |
| `visualization.py` | all figures |
| `mathematical_explanations.py` | educational text |
| `ui/` | theme, components and the nine pages |
""")
    st.markdown("## Results")
    if res:
        v, tr = res.metrics["val"], res.metrics["train"]
        s = (f"Configuration: N = {res.cfg.reservoir_size}, ρ = {res.cfg.spectral_radius}, sparsity = {res.cfg.sparsity}, leaking rate = {res.cfg.leaking_rate}, λ = {res.cfg.ridge_lambda:g}, "
             f"washout = {res.cfg.washout}, L = {res.cfg.seq_len}, seed = {res.cfg.seed}.\n\n"
             f"- Training: RMSE {tr['RMSE']:.2f}, MAE {tr['MAE']:.2f}, R² {tr['R2']:.3f}\n- Validation: RMSE {v['RMSE']:.2f}, MAE {v['MAE']:.2f}, R² {v['R2']:.3f}\n")
        if ss["test_metrics"]:
            t = ss["test_metrics"]; s += f"- Test (final): RMSE {t['RMSE']:.2f}, MAE {t['MAE']:.2f}, R² {t['R2']:.3f}\n"
        else:
            s += "- Test: not yet evaluated (run the final test evaluation in Training Studio).\n"
        st.markdown(s + "\nThese numbers are read from the model currently loaded in the app.")
    else:
        st.info("Train a model to fill this section with its real results.")
    st.markdown(f"""
## Limitations
- The dataset contains {prep.gaps} places where the next recorded row is not exactly one hour later (hours with no rentals are absent). Lags and 'next hour' follow row order.
- Only two years of data; the model has not seen a full third season cycle, and 2012 demand is higher than 2011, so test-period shift is expected.
- One random reservoir per seed; results vary slightly with the seed.
- Weather of the predicted hour is unknown at forecast time, so the model uses the current weather only.
- Peak hours with unusual events are hard to predict.

## Future scope
- Ensembles of reservoirs with different seeds; deep (stacked) reservoirs.
- Multi-step-ahead forecasting.
- Weather forecasts as additional inputs.
- Station-level demand and rebalancing decisions.

## Viva preparation
""")
    for q, a in VIVA:
        with st.expander(q):
            st.write(a)
