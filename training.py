"""ESN training pipeline: collect reservoir states, solve the ridge readout, evaluate, tune on validation."""
import time
from dataclasses import dataclass
import numpy as np
import pandas as pd
from config import ESNConfig, MODEL_DIR
from esn_model import EchoStateNetwork
from evaluation import metrics
from preprocessing import Prepared


@dataclass
class TrainResult:
    model: EchoStateNetwork
    cfg: ESNConfig
    states: np.ndarray          # reservoir states for the WHOLE chronological sequence (n, N)
    pred: np.ndarray            # de-scaled predictions for every row (n,)
    metrics: dict               # train / val (test added only by final_test_evaluation)
    seconds: dict
    spectral_radius: float


def _predict_all(model, prep: Prepared, S):
    ys = model.readout(prep.X, S)
    return prep.y_scaler.inverse_transform(ys.reshape(-1, 1)).ravel()


def _split_metrics(prep, pred, split, washout=0):
    s = prep.idx[split]
    a = s.start + (washout if split == "train" else 0)
    return metrics(prep.y_raw[a:s.stop], pred[a:s.stop])


def train_esn(prep: Prepared, cfg: ESNConfig, progress=None) -> TrainResult:
    """Train ONLY the readout. The reservoir runs once over the sequence (causal, left to right);
    the readout is fitted on training rows after the washout period."""
    t0 = time.perf_counter()
    if progress: progress(0.05, "Initialising fixed random reservoir (W_in, W, b)")
    model = EchoStateNetwork(prep.X.shape[1], cfg)
    t1 = time.perf_counter()
    if progress: progress(0.2, "Driving reservoir with the input sequence and collecting states")
    S = model.run(prep.X)
    t2 = time.perf_counter()
    if progress: progress(0.8, "Solving ridge readout  W_out = Y Xᵀ (X Xᵀ + λI)⁻¹")
    tr = prep.idx["train"]
    model.fit_readout(prep.X[tr], S[tr], prep.y[tr])
    t3 = time.perf_counter()
    pred = np.clip(_predict_all(model, prep, S), 0, None)
    m = {"train": _split_metrics(prep, pred, "train", cfg.washout), "val": _split_metrics(prep, pred, "val")}
    if progress: progress(1.0, "Done")
    sec = {"init": t1 - t0, "states": t2 - t1, "readout": t3 - t2, "total": time.perf_counter() - t0}
    return TrainResult(model, cfg, S, pred, m, sec, float(np.max(np.abs(np.linalg.eigvals(model.W)))) if cfg.reservoir_size <= 800 else cfg.spectral_radius)


def final_test_evaluation(res: TrainResult, prep: Prepared) -> dict:
    """The ONLY place where test metrics are computed (call once hyper-parameters are frozen)."""
    return _split_metrics(prep, res.pred, "test")


def tune_on_validation(prep: Prepared, base: ESNConfig, trials=12, seed=0, progress=None) -> pd.DataFrame:
    """Random search over reservoir hyper-parameters; the score is VALIDATION RMSE (test never touched)."""
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(trials):
        c = ESNConfig(**base.to_dict())
        c.spectral_radius = float(rng.choice([0.3, 0.5, 0.7, 0.9, 0.95, 1.1]))
        c.input_scaling = float(rng.choice([0.1, 0.3, 0.5, 1.0]))
        c.leaking_rate = float(rng.choice([0.3, 0.6, 1.0]))
        c.ridge_lambda = float(rng.choice([1e-4, 1e-2, 1.0, 10.0]))
        r = train_esn(prep, c)
        rows.append({**{k: getattr(c, k) for k in ["spectral_radius", "input_scaling", "leaking_rate", "ridge_lambda"]},
                     "val_RMSE": r.metrics["val"]["RMSE"], "val_MAE": r.metrics["val"]["MAE"], "val_R2": r.metrics["val"]["R2"]})
        if progress: progress((i + 1) / trials, f"Trial {i + 1}/{trials}")
    return pd.DataFrame(rows).sort_values("val_RMSE").reset_index(drop=True)


def sweep_parameter(prep: Prepared, base: ESNConfig, name: str, values) -> pd.DataFrame:
    rows = []
    for v in values:
        c = ESNConfig(**base.to_dict()); setattr(c, name, v)
        r = train_esn(prep, c)
        rows.append({name: v, "train_RMSE": r.metrics["train"]["RMSE"], "val_RMSE": r.metrics["val"]["RMSE"]})
    return pd.DataFrame(rows)


def save_model(res: TrainResult, prep: Prepared, name="cyclesense_esn") -> str:
    MODEL_DIR.mkdir(exist_ok=True)
    path = MODEL_DIR / f"{name}.npz"
    xs, ys = prep.x_scaler, prep.y_scaler
    res.model.save(path, extra={"x_min": xs.data_min_, "x_max": xs.data_max_,
                                "y_mean": ys.mean_, "y_scale": ys.scale_,
                                "seq_len": prep.seq_len, "use_next": int(prep.use_next_calendar)})
    return str(path)


def load_model(path, df: pd.DataFrame):
    """Restore a saved ESN and rebuild the data pipeline with the SAVED scalers (no refitting)."""
    from sklearn.preprocessing import MinMaxScaler, StandardScaler
    from preprocessing import prepare
    model, z = EchoStateNetwork.load(path)
    xs = MinMaxScaler((-1, 1)); xs.data_min_, xs.data_max_ = z["x_min"], z["x_max"]
    rng_ = xs.data_max_ - xs.data_min_; rng_[rng_ == 0] = 1.0
    xs.scale_ = 2.0 / rng_; xs.min_ = -1.0 - xs.data_min_ * xs.scale_
    xs.data_range_, xs.n_features_in_, xs.feature_range = rng_, len(rng_), (-1, 1)
    ys = StandardScaler(); ys.mean_, ys.scale_ = z["y_mean"], z["y_scale"]
    ys.var_ = ys.scale_ ** 2; ys.n_features_in_ = 1; ys.n_samples_seen_ = 1
    prep = prepare(df, int(z["seq_len"]), bool(int(z["use_next"])), xs, ys)
    S = model.run(prep.X)
    pred = np.clip(_predict_all(model, prep, S), 0, None)
    m = {"train": _split_metrics(prep, pred, "train", model.cfg.washout), "val": _split_metrics(prep, pred, "val")}
    return TrainResult(model, model.cfg, S, pred, m, {"init": 0.0, "states": 0.0, "readout": 0.0, "total": 0.0}, model.cfg.spectral_radius), prep
