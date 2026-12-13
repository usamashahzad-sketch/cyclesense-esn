"""Session-state helpers shared by every page."""
import streamlit as st
from config import ESNConfig
from data_loader import load_official
from preprocessing import prepare


def init():
    ss = st.session_state
    ss.setdefault("cfg", ESNConfig())
    ss.setdefault("source", "UCI hour.csv (official)")
    ss.setdefault("result", None)
    ss.setdefault("prep", None)
    ss.setdefault("test_metrics", None)
    ss.setdefault("tuning", None)
    if "df" not in ss:
        ss["df"] = _official()


@st.cache_data(show_spinner="Loading dataset…")
def _official():
    return load_official()


def get_prep(cfg=None):
    """Prepared data for the current seq_len / calendar setting (re-built only if those change)."""
    cfg = cfg or st.session_state["cfg"]
    key = (cfg.seq_len, cfg.use_next_calendar, id(st.session_state["df"]))
    if st.session_state.get("prep_key") != key or st.session_state.get("prep") is None:
        st.session_state["prep"] = prepare(st.session_state["df"], cfg.seq_len, cfg.use_next_calendar)
        st.session_state["prep_key"] = key
    return st.session_state["prep"]


def trained():
    return st.session_state.get("result") is not None
