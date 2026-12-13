"""Regression metrics (MAE, RMSE, R2, MAPE with zero handling) and residual analysis."""
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


def mape(y, yhat, eps_min=1.0):
    """Mean absolute percentage error ignoring observations with |y| < eps_min (avoids division by ~0)."""
    y, yhat = np.asarray(y, float), np.asarray(yhat, float)
    m = np.abs(y) >= eps_min
    if not m.any():
        return float("nan")
    return float(np.mean(np.abs((y[m] - yhat[m]) / y[m])) * 100)


def metrics(y, yhat) -> dict:
    return {"MAE": float(mean_absolute_error(y, yhat)),
            "RMSE": float(np.sqrt(mean_squared_error(y, yhat))),
            "R2": float(r2_score(y, yhat)),
            "MAPE (%)": mape(y, yhat),
            "n": int(len(y))}


def residual_frame(frame: pd.DataFrame, yhat: np.ndarray) -> pd.DataFrame:
    out = pd.DataFrame({"target_time": frame["target_time"].to_numpy(),
                        "actual": frame["target"].to_numpy(), "predicted": yhat})
    out["residual"] = out["actual"] - out["predicted"]
    out["abs_error"] = out["residual"].abs()
    t = pd.to_datetime(out["target_time"])
    out["hour"], out["weekday"] = t.dt.hour, (t.dt.dayofweek + 1) % 7
    return out
