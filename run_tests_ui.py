"""Headless test of every page with Streamlit's AppTest (no browser needed)."""
from streamlit.testing.v1 import AppTest

PAGES = ["overview", "explorer", "analytics", "architecture", "training_studio", "prediction", "evaluation_page", "math_lab", "documentation"]
SRC = """
import streamlit as st
from ui import theme
from ui.pages import {m}
theme.inject()
{pre}
{m}.render()
"""
bad = 0

def check(at, label):
    global bad
    ex = [e.value for e in at.exception]
    print(("FAIL " if ex else "ok   ") + label, ex[:1] if ex else "")
    bad += bool(ex)

# 1) every page before training
for m in PAGES:
    at = AppTest.from_string(SRC.format(m=m, pre=""), default_timeout=240); at.run(); check(at, f"{m} (untrained)")

# 2) train through the Training Studio UI, then run final test
at = AppTest.from_string(SRC.format(m="training_studio", pre=""), default_timeout=300); at.run()
next(b for b in at.button if b.label == "Train ESN").click().run(); check(at, "training_studio: Train ESN")
assert at.session_state["result"] is not None
next(b for b in at.button if b.label == "Run final test evaluation").click().run(); check(at, "training_studio: final test")
assert at.session_state["test_metrics"] is not None
next(b for b in at.button if b.label == "Save trained model").click().run(); check(at, "training_studio: save")
next(b for b in at.button if b.label == "Load selected model").click().run(); check(at, "training_studio: load")
next(b for b in at.button if b.label.startswith("Sweep")).click().run(); check(at, "training_studio: sweep")
next(b for b in at.button if b.label.startswith("Tune")).click().run(); check(at, "training_studio: tune")
state = {k: at.session_state[k] for k in ["result", "result_prep", "cfg", "test_metrics", "df"]}

# 3) trained-state pages share the session
for m in PAGES:
    t = AppTest.from_string(SRC.format(m=m, pre=""), default_timeout=300)
    for k in ["result", "result_prep", "cfg", "test_metrics", "df"]:
        t.session_state[k] = state[k]
    t.run(); check(t, f"{m} (trained)")
    if m == "prediction":
        next(b for b in t.button if b.label.startswith("Save CSV")).click().run(); check(t, "prediction: save csv")
print("FAILURES:", bad)
