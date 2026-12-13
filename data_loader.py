"""Dataset loading, validation and quality reports for the UCI Bike Sharing hourly data."""
import io
import zipfile
import urllib.request
import pandas as pd
from config import DATA_PATH, REQUIRED_COLUMNS, UCI_ZIP, UCI_PAGE


def validate_columns(df: pd.DataFrame):
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}. Expected the UCI hour.csv schema.")


def download_official(dest=DATA_PATH) -> str:
    """Download hour.csv from the official UCI archive (needs internet)."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    with urllib.request.urlopen(UCI_ZIP, timeout=60) as r:
        data = r.read()
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        dest.write_bytes(z.read("hour.csv"))
    return str(dest)


def load_official(path=DATA_PATH) -> pd.DataFrame:
    if not path.exists():
        try:
            download_official(path)
        except Exception as e:  # noqa: BLE001
            raise FileNotFoundError(
                f"hour.csv not found at {path} and automatic download failed ({e}). "
                f"Download it from {UCI_PAGE} and place hour.csv in the data/ folder.") from e
    df = pd.read_csv(path)
    validate_columns(df)
    return df


def load_uploaded(file) -> pd.DataFrame:
    df = pd.read_csv(file)
    validate_columns(df)
    return df


def quality_report(df: pd.DataFrame) -> dict:
    ts = pd.to_datetime(df["dteday"]) + pd.to_timedelta(df["hr"], unit="h")
    ts = ts.sort_values()
    full = pd.date_range(ts.min(), ts.max(), freq="h")
    return {
        "rows": len(df), "columns": df.shape[1],
        "missing_total": int(df.isna().sum().sum()),
        "duplicate_rows": int(df.duplicated().sum()),
        "duplicate_timestamps": int(ts.duplicated().sum()),
        "start": ts.min(), "end": ts.max(),
        "missing_hours_in_range": int(len(full) - ts.nunique()),
        "leak_check": bool((df["casual"] + df["registered"] == df["cnt"]).all()),
    }
