import numpy as np
import streamlit as st
import pandas as pd
from config import ESNConfig, COLORS as C
from esn_model import EchoStateNetwork
from ui import state
from ui.components import page_header, note, chart, kpi_row
import visualization as V

PARTS = {
    "Input layer": ("u(t)", "The information available at hour t: weather, calendar (as sine/cosine), and the last L hourly rental counts. Fed in unchanged; nothing here is learned.", "fixed"),
    "Input weights": ("W_in", "A random N × d matrix, drawn once and never changed. It spreads every input over all reservoir neurons. Input scaling controls its size.", "fixed"),
    "Reservoir": ("x(t)", "N neurons with sparse random recurrent links W (rescaled to spectral radius ρ). Each neuron sees the inputs plus other neurons' previous states, so the state x(t) summarises recent history. W is fixed.", "fixed"),
    "Output weights": ("W_out", "The only trained part: one weight for each of 1 + d + N values. Found in one step with ridge regression.", "trained"),
    "Prediction": ("ŷ(t)", "Predicted rentals for the next hour (standardised, then converted back to bicycle counts).", "out"),
}


def diagram(sel):
    def op(k): return 1.0 if sel in (None, k) else 0.28
    def col(k): return C["emerald"] if PARTS[k][2] == "trained" else C["teal"]
    s = ['<svg viewBox="0 0 980 340" xmlns="http://www.w3.org/2000/svg" style="width:100%;height:auto;font-family:Geist,Segoe UI,sans-serif">',
         '<defs><marker id="ar" markerWidth="8" markerHeight="8" refX="7" refY="4" orient="auto"><path d="M0,0 L8,4 L0,8 z" fill="#8A9794"/></marker></defs>']
    # input nodes
    ys = [60, 110, 160, 210, 260]
    s.append(f'<g opacity="{op("Input layer")}">')
    for y in ys:
        s.append(f'<circle cx="90" cy="{y}" r="13" fill="rgba(25,227,208,0.12)" stroke="{C["teal"]}" stroke-width="1.5"/>')
    s.append(f'<text x="90" y="305" fill="{C["text"]}" font-size="13" text-anchor="middle">Input u(t)</text><text x="90" y="322" fill="{C["muted"]}" font-size="11" text-anchor="middle">weather · time · past rentals</text></g>')
    # reservoir positions
    rng = np.random.default_rng(3)
    ang = np.linspace(0, 2 * np.pi, 11)[:-1]
    pts = [(500 + 95 * np.cos(a) * (0.75 + 0.3 * rng.random()), 165 + 95 * np.sin(a) * (0.75 + 0.3 * rng.random())) for a in ang]
    # W_in
    s.append(f'<g opacity="{op("Input weights")}" stroke="{C["teal"]}" stroke-width="1" stroke-dasharray="4 3" fill="none">')
    for y in ys:
        for p in pts[::2]:
            s.append(f'<line x1="103" y1="{y}" x2="{p[0]:.0f}" y2="{p[1]:.0f}" opacity="0.35"/>')
    s.append(f'<text x="285" y="28" fill="{C["text"]}" font-size="13" text-anchor="middle" stroke="none">W_in (fixed, random)</text></g>')
    # reservoir
    s.append(f'<g opacity="{op("Reservoir")}">')
    s.append(f'<circle cx="500" cy="165" r="130" fill="rgba(255,255,255,0.025)" stroke="{C["border"]}"/>')
    rr = np.random.default_rng(7)
    for i in range(len(pts)):
        for j in rr.choice(len(pts), 2, replace=False):
            if i != j:
                s.append(f'<line x1="{pts[i][0]:.0f}" y1="{pts[i][1]:.0f}" x2="{pts[j][0]:.0f}" y2="{pts[j][1]:.0f}" stroke="{C["teal"]}" stroke-width="1" opacity="0.45" marker-end="url(#ar)"/>')
    for p in pts:
        s.append(f'<circle cx="{p[0]:.0f}" cy="{p[1]:.0f}" r="9" fill="rgba(25,227,208,0.18)" stroke="{C["teal"]}" stroke-width="1.5"/>')
    s.append(f'<path d="M560 40 C 600 -5, 650 5, 625 55" fill="none" stroke="{C["amber"]}" stroke-width="1.4" marker-end="url(#ar)"/>')
    s.append(f'<text x="640" y="22" fill="{C["amber"]}" font-size="11">x(t−1) feeds back</text>')
    s.append(f'<text x="500" y="322" fill="{C["text"]}" font-size="13" text-anchor="middle">Reservoir x(t) · recurrent W (fixed)</text></g>')
    # W_out
    s.append(f'<g opacity="{op("Output weights")}" stroke="{C["emerald"]}" stroke-width="2.2" fill="none">')
    for p in pts[::2]:
        s.append(f'<line x1="{p[0]+10:.0f}" y1="{p[1]:.0f}" x2="860" y2="165" opacity="0.6"/>')
    s.append(f'<text x="745" y="28" fill="{C["emerald"]}" font-size="13" text-anchor="middle" stroke="none">W_out (trained by ridge)</text></g>')
    s.append(f'<g opacity="{op("Prediction")}"><circle cx="885" cy="165" r="22" fill="rgba(16,185,129,0.2)" stroke="{C["emerald"]}" stroke-width="2"/>'
             f'<text x="885" y="215" fill="{C["text"]}" font-size="13" text-anchor="middle">ŷ(t)</text><text x="885" y="232" fill="{C["muted"]}" font-size="11" text-anchor="middle">next-hour rentals</text></g>')
    s.append('</svg>')
    return "".join(s)


def render():
    state.init()
    page_header("network", "ESN architecture lab", "Input → input weights → reservoir → output weights → prediction")
    sel = st.radio("Inspect component", list(PARTS), horizontal=True, label_visibility="collapsed")
    with st.container(key="card_diagram"):
        st.markdown(diagram(sel), unsafe_allow_html=True)
    sym, text, kind = PARTS[sel]
    badge = {"fixed": '<span class="pill">fixed random</span>', "trained": '<span class="pill ok">trained</span>'}.get(kind, '<span class="pill">result</span>')
    st.markdown(f"**{sel}** · `{sym}` · {badge}", unsafe_allow_html=True)
    st.write(text)
    note("Teal dashed = fixed random weights. Emerald = the only trainable weights. The amber loop is the memory: the previous reservoir state is an input to the next one.")

    st.subheader("Explore the reservoir")
    prep = st.session_state.get("result_prep") or state.get_prep()
    c = st.columns(5)
    N = c[0].slider("Neurons", 10, 120, 40, 10)
    rho = c[1].slider("Spectral radius ρ", 0.1, 1.6, 0.9, 0.05)
    iscale = c[2].slider("Input scaling", 0.05, 2.0, 0.5, 0.05)
    leak = c[3].slider("Leaking rate", 0.1, 1.0, 1.0, 0.1)
    sparsity = c[4].slider("Sparsity", 0.0, 0.98, 0.8, 0.02)
    cfg = ESNConfig(reservoir_size=N, spectral_radius=rho, input_scaling=iscale, leaking_rate=leak, sparsity=sparsity, seed=42, seq_len=prep.seq_len)
    esn = EchoStateNetwork(prep.X.shape[1], cfg)
    a = prep.idx["val"].start
    window = st.slider("Hours to simulate", 48, 336, 168, 24)
    S = esn.run(prep.X[a:a + window])
    times = prep.frame["timestamp"].iloc[a:a + window]
    kpi_row([("Measured spectral radius", f"{np.max(np.abs(np.linalg.eigvals(esn.W))):.3f}", f"target ρ = {rho}"),
             ("Mean |activation|", f"{np.abs(S).mean():.3f}", "closer to 1 = more saturation"),
             ("Saturated neurons", f"{(np.abs(S) > 0.95).mean() * 100:.1f}%", "|x| > 0.95"),
             ("Non-zero weights in W", f"{(esn.W != 0).mean() * 100:.1f}%", f"sparsity {sparsity:.2f}")])
    st.write("")
    c1, c2 = st.columns([1.5, 1])
    with c1:
        chart(V.reservoir_heatmap(S, times, 60), "Each row is a neuron, each column an hour. Patterns follow the daily rhythm of the inputs; changing ρ or the leaking rate changes how long they persist.")
        chart(V.reservoir_traces(S), "Five neurons over time. Slow, smooth curves = long memory (small leaking rate); jagged curves = fast reaction to the inputs.")
    with c2:
        st.pyplot(V.eigen_plot(esn.W, rho), clear_figure=True)
        note("Eigenvalues of the recurrent matrix W. They sit inside the circle of radius ρ; keeping that circle below the red unit circle is the usual guideline for the Echo State Property.")
    res = st.session_state.get("result")
    if res:
        st.subheader("States of your trained reservoir")
        b = prep.idx["val"].start
        chart(V.reservoir_heatmap(res.states[b:b + 168], prep.frame["timestamp"].iloc[b:b + 168], 60), "Real reservoir states from the trained ESN over one week of the validation period.", key="trained_states")
