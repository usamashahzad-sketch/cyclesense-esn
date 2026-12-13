"""Feature engineering, chronological splitting and train-only scaling.

Alignment rule (no future leakage):
    row i holds information known at the END of hour t_i
        -> u(t_i) = [weather/calendar of hour t_i, cnt(t_i), cnt(t_i - 1), ..., cnt(t_i - L + 1),
                     calendar encoding of hour t_i + 1h (deterministic, known in advance)]
    target of row i = cnt(t_i + 1)  (the next recorded hour)
"""
from dataclasses import dataclass, field
import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from config import (BASE_FEATURES, CYCLIC_FEATURES, NEXT_CALENDAR, TARGET, TRAIN_FRAC, VAL_FRAC)


def _cyc(values, period):
    ang = 2 * np.pi * values / period
    return np.sin(ang), np.cos(ang)


def build_frame(df: pd.DataFrame, seq_len: int, use_next_calendar: bool = True) -> pd.DataFrame:
    """Parse timestamps, sort chronologically, encode cyclic time, add lags and the next-hour target."""
    d = df.copy()
    d["timestamp"] = pd.to_datetime(d["dteday"]) + pd.to_timedelta(d["hr"], unit="h")
    d = d.sort_values("timestamp").drop_duplicates("timestamp").reset_index(drop=True)
    d["hour_sin"], d["hour_cos"] = _cyc(d["hr"], 24)
    d["weekday_sin"], d["weekday_cos"] = _cyc(d["weekday"], 7)
    d["month_sin"], d["month_cos"] = _cyc(d["mnth"] - 1, 12)
    nxt = d["timestamp"] + pd.Timedelta(hours=1)
    d["next_hour_sin"], d["next_hour_cos"] = _cyc(nxt.dt.hour, 24)
    d["next_weekday_sin"], d["next_weekday_cos"] = _cyc((nxt.dt.dayofweek + 1) % 7, 7)
    d["next_month_sin"], d["next_month_cos"] = _cyc(nxt.dt.month - 1, 12)
    for k in range(seq_len):                       # cnt_lag0 = current hour, lag k = k hours back
        d[f"cnt_lag{k}"] = d[TARGET].shift(k)      # shift(k) looks BACKWARD only
    d["target"] = d[TARGET].shift(-1)              # next recorded hour
    d["target_time"] = d["timestamp"].shift(-1)
    d = d.iloc[seq_len - 1:-1].reset_index(drop=True)   # drop rows with undefined lags / target
    return d


def feature_names(seq_len: int, use_next_calendar: bool = True):
    names = BASE_FEATURES + CYCLIC_FEATURES + (NEXT_CALENDAR if use_next_calendar else [])
    return names + [f"cnt_lag{k}" for k in range(seq_len)]


@dataclass
class Prepared:
    frame: pd.DataFrame
    names: list
    X: np.ndarray            # scaled inputs  (n, d)
    y: np.ndarray            # scaled targets (n,)
    y_raw: np.ndarray
    idx: dict                # {'train': slice, 'val': slice, 'test': slice}
    x_scaler: MinMaxScaler
    y_scaler: StandardScaler
    seq_len: int
    use_next_calendar: bool
    gaps: int = 0
    info: dict = field(default_factory=dict)


def prepare(df: pd.DataFrame, seq_len=24, use_next_calendar=True, x_scaler=None, y_scaler=None) -> Prepared:
    frame = build_frame(df, seq_len, use_next_calendar)
    names = feature_names(seq_len, use_next_calendar)
    n = len(frame)
    n_tr, n_va = int(n * TRAIN_FRAC), int(n * VAL_FRAC)
    idx = {"train": slice(0, n_tr), "val": slice(n_tr, n_tr + n_va), "test": slice(n_tr + n_va, n)}
    Xr = frame[names].to_numpy(float)
    yr = frame["target"].to_numpy(float)
    if x_scaler is None:                           # fit on TRAINING rows only
        x_scaler = MinMaxScaler((-1, 1)).fit(Xr[idx["train"]])
        y_scaler = StandardScaler().fit(yr[idx["train"]].reshape(-1, 1))
    X = x_scaler.transform(Xr)
    y = y_scaler.transform(yr.reshape(-1, 1)).ravel()
    gaps = int((frame["target_time"] - frame["timestamp"] != pd.Timedelta(hours=1)).sum())
    info = {"n_samples": n, "n_features": len(names),
            **{f"{k}_n": (s.stop - s.start) for k, s in idx.items()},
            **{f"{k}_range": (frame["timestamp"].iloc[s.start], frame["timestamp"].iloc[s.stop - 1])
               for k, s in idx.items()}}
    return Prepared(frame, names, X, y, yr, idx, x_scaler, y_scaler, seq_len, use_next_calendar, gaps, info)
