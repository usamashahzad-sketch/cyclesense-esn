"""End-to-end check of the non-UI pipeline: load -> preprocess -> ESN -> train -> evaluate -> save/load."""
import numpy as np, tempfile, os
from config import ESNConfig
from data_loader import load_official
from preprocessing import prepare
from training import train_esn, final_test_evaluation, save_model, load_model

df = load_official()
cfg = ESNConfig()
prep = prepare(df, cfg.seq_len, cfg.use_next_calendar)
print("samples", prep.info["n_samples"], "features", prep.info["n_features"], "gaps", prep.gaps)
# leakage checks
assert not {"casual", "registered", "instant", "dteday"} & set(prep.names)
assert (prep.frame["target"].to_numpy()[:-1] == prep.frame["cnt"].to_numpy()[1:]).mean() > 0.99
assert prep.frame["timestamp"].is_monotonic_increasing
res = train_esn(prep, cfg)
print({k: {a: round(b, 3) for a, b in v.items()} for k, v in res.metrics.items()}, res.seconds)
assert abs(res.spectral_radius - cfg.spectral_radius) < 1e-6
p = save_model(res, prep, "smoke")
res2, prep2 = load_model(p, df)
assert np.allclose(res.pred, res2.pred), "save/load mismatch"
print("test (final):", {a: round(b, 3) for a, b in final_test_evaluation(res, prep).items()})
os.remove(p); print("SMOKE OK")
