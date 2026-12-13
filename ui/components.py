"""Reusable UI building blocks."""
import streamlit as st
from ui.theme import icon


def page_header(ic, title, subtitle):
    st.markdown(f'<div class="ph"><div class="ic">{icon(ic, 22)}</div><div><h1>{title}</h1><p>{subtitle}</p></div></div>',
                unsafe_allow_html=True)


def kpi(label, value, sub="", accent=False):
    st.markdown(f'<div class="kpi {"accent" if accent else ""}"><div class="l">{label}</div><div class="v">{value}</div>'
                f'<div class="s">{sub}</div></div>', unsafe_allow_html=True)


def kpi_row(items):
    cols = st.columns(len(items))
    for c, it in zip(cols, items):
        with c:
            kpi(*it) if isinstance(it, tuple) else kpi(**it)


def note(text):
    st.markdown(f'<div class="note">{text}</div>', unsafe_allow_html=True)


def pill(text, kind=""):
    return f'<span class="pill {kind}">{text}</span>'


def chart(fig, explanation=None, key=None):
    st.plotly_chart(fig, width="stretch", key=key, config={"displaylogo": False})
    if explanation:
        note(explanation)


def empty_state(msg):
    st.markdown(f'<div class="glass" style="text-align:center;color:#8A9794;padding:2rem">{msg}</div>', unsafe_allow_html=True)
