# CycleSense ESN
**Intelligent Bicycle Rental Demand Prediction System** — an Echo State Network time-series forecasting app (university ANN project).

Predicts the number of bicycles rented in the **next hour** using the UCI Bike Sharing hourly dataset (`hour.csv`, 17,379 rows, 2011–2012). The only predictive model is an ESN written directly in NumPy. Ridge regression is used solely to train the ESN's output (readout) weights.

## Run (Windows, PowerShell)
```powershell
cd cyclesense
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
streamlit run app.py
```
`data/hour.csv` is included. If it is missing, the app downloads it from the official UCI archive, or place the file there manually from https://archive.ics.uci.edu/dataset/275/bike-sharing-dataset.

Verification scripts (optional): `python smoke_test.py` (data → ESN → save/load) and `python run_tests_ui.py` (headless run of all pages and the train/test/save/load/export workflow).

## Project structure
| File | Purpose |
|---|---|
| `app.py` | entry point, navigation |
| `config.py` | paths, `ESNConfig` hyper-parameters, column descriptions, colours |
| `data_loader.py` | load / validate / quality report |
| `preprocessing.py` | timestamps, cyclic encodings, lags, chronological split, train-only scaling |
| `esn_model.py` | **the ESN**: reservoir, spectral scaling, leaky update, ridge readout, persistence |
| `training.py` | training pipeline, validation search, sweeps, final test evaluation, save/load |
| `evaluation.py` | MAE, RMSE, R², MAPE (zero-safe), residuals |
| `visualization.py` | all Plotly / Matplotlib figures |
| `mathematical_explanations.py` | equations, symbols, ESP text, viva Q&A |
| `ui/` | `theme.py` (glassmorphism CSS, Lucide icons), `components.py`, `state.py`, `pages/` (9 pages) |

## Data handling (leakage prevention)
- `casual`, `registered` never used (`cnt = casual + registered`); `instant` dropped; `dteday` + `hr` parsed into a timestamp.
- Data sorted chronologically, split 70/15/15 in order, never shuffled.
- Scalers fitted on training rows only.
- Row *i* contains information up to hour *tᵢ* (current features, `cnt` lags 0…L−1, calendar encoding of hour *tᵢ*+1); target = `cnt` at the next row. Lags look backward only.
- Test metrics are computed only when you press **Run final test evaluation**.

## ESN equations (see `esn_model.py`)
- `x(t) = (1−a)·x(t−1) + a·tanh(W_in·u(t) + W·x(t−1) + b)`  (a = 1 → standard ESN)
- `ŷ(t) = W_out [1; u(t); x(t)]`
- `W_out = Y Xᵀ (X Xᵀ + λI)⁻¹`, solved with `scipy.linalg.solve` (no explicit inverse)
- `W` is sparse and rescaled so its spectral radius equals ρ. `W_in`, `W`, `b` stay fixed; only `W_out` is trained. There are no epochs.

## Notes
- Hyper-parameter search is on validation RMSE only.
- Saved models (`models/*.npz`) contain the ESN weights, config and scaler parameters; loading reproduces predictions exactly.
- Limitations are listed on the Project documentation page (e.g. 75 places where the next recorded row is more than one hour later).
