"""Central configuration: paths, ESN hyper-parameters, dataset metadata, colours."""
from dataclasses import dataclass, asdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "data" / "hour.csv"
MODEL_DIR = ROOT / "models"
EXPORT_DIR = ROOT / "exports"
UCI_PAGE = "https://archive.ics.uci.edu/dataset/275/bike-sharing-dataset"
UCI_ZIP = "https://archive.ics.uci.edu/static/public/275/bike+sharing+dataset.zip"

TARGET = "cnt"
LEAKY_COLUMNS = ["casual", "registered"]      # cnt = casual + registered -> target leakage
DROP_COLUMNS = ["instant"]                      # record identifier, no information
REQUIRED_COLUMNS = ["instant", "dteday", "season", "yr", "mnth", "hr", "holiday", "weekday",
                    "workingday", "weathersit", "temp", "atemp", "hum", "windspeed",
                    "casual", "registered", "cnt"]
BASE_FEATURES = ["season", "yr", "mnth", "hr", "holiday", "weekday", "workingday",
                 "weathersit", "temp", "atemp", "hum", "windspeed"]
CYCLIC_FEATURES = ["hour_sin", "hour_cos", "weekday_sin", "weekday_cos", "month_sin", "month_cos"]
NEXT_CALENDAR = ["next_hour_sin", "next_hour_cos", "next_weekday_sin", "next_weekday_cos",
                 "next_month_sin", "next_month_cos"]

TRAIN_FRAC, VAL_FRAC = 0.70, 0.15              # test = remaining 15 %

COLUMN_INFO = {
    "instant": ("Record index", "Identifier only. Removed (no predictive meaning)."),
    "dteday": ("Date", "Parsed to a timestamp together with hr; raw string not used."),
    "season": ("Season", "1 winter, 2 spring, 3 summer, 4 fall."),
    "yr": ("Year", "0 = 2011, 1 = 2012."),
    "mnth": ("Month", "1 to 12."),
    "hr": ("Hour", "0 to 23."),
    "holiday": ("Holiday flag", "1 if the day is a public holiday."),
    "weekday": ("Day of week", "0 = Sunday ... 6 = Saturday."),
    "workingday": ("Working day", "1 if neither weekend nor holiday."),
    "weathersit": ("Weather situation", "1 clear, 2 mist/cloudy, 3 light rain/snow, 4 heavy rain/snow."),
    "temp": ("Temperature", "Normalised (divided by 41 °C)."),
    "atemp": ("Feels-like temp.", "Normalised (divided by 50 °C)."),
    "hum": ("Humidity", "Normalised (divided by 100)."),
    "windspeed": ("Wind speed", "Normalised (divided by 67)."),
    "casual": ("Casual riders", "LEAKAGE: part of cnt. Never used as input."),
    "registered": ("Registered riders", "LEAKAGE: part of cnt. Never used as input."),
    "cnt": ("Total rentals", "TARGET. cnt = casual + registered, per hour."),
}
WEATHER_LABELS = {1: "Clear", 2: "Mist / cloudy", 3: "Light rain / snow", 4: "Heavy rain / snow"}
SEASON_LABELS = {1: "Winter", 2: "Spring", 3: "Summer", 4: "Fall"}
WEEKDAY_LABELS = {0: "Sun", 1: "Mon", 2: "Tue", 3: "Wed", 4: "Thu", 5: "Fri", 6: "Sat"}

COLORS = dict(bg="#050607", panel="rgba(255,255,255,0.035)", border="rgba(255,255,255,0.09)",
              teal="#19E3D0", emerald="#10B981", text="#E8EDEC", muted="#8A9794",
              amber="#F5B544", rose="#F0647E", grid="rgba(255,255,255,0.06)")


@dataclass
class ESNConfig:
    """All ESN hyper-parameters. Note: an ESN has NO training epochs."""
    reservoir_size: int = 300
    spectral_radius: float = 0.9
    input_scaling: float = 0.5
    sparsity: float = 0.90          # fraction of ZERO entries in W (0.9 -> 10 % connected)
    leaking_rate: float = 1.0       # 1.0 = standard ESN, <1 = leaky integrator
    ridge_lambda: float = 1e-2
    washout: int = 100
    seed: int = 42
    seq_len: int = 24               # number of past hourly cnt values given to the input
    bias_scaling: float = 0.1
    use_next_calendar: bool = True  # hour/weekday/month of the hour being predicted (known in advance)

    def to_dict(self):
        return asdict(self)
