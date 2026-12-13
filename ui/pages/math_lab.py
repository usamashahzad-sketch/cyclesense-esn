import math
import numpy as np
import pandas as pd
import streamlit as st
from config import ESNConfig
from esn_model import EchoStateNetwork
from mathematical_explanations import EQUATIONS, ESP_TEXT, HYPERPARAMETERS
from ui import state
from ui.components import page_header, note, chart
import visualization as V


def M(A, f=".3f"):
    A = np.atleast_2d(np.asarray(A, float))
    rows = [" & ".join(format(v, f) for v in r) for r in A]
    return r"\begin{bmatrix}" + r"\\".join(rows) + r"\end{bmatrix}"


def _equations():
    for e in EQUATIONS:
        with st.container(key=f"card_eq_{e['name'][:5]}"):
            st.markdown(f"### {e['name']}")
            st.latex(e["latex"])
            st.markdown(f"**What it means.** {e['meaning']}  \n**Why it is used.** {e['why']}  \n**Effect on prediction.** {e['effect']}  \n**In the source code:** `{e['code']}`")
            st.dataframe(pd.DataFrame(e["symbols"], columns=["Symbol", "Meaning", "Dimension"]), hide_index=True, width="stretch")


def _dimensions():
    prep = st.session_state.get("result_prep") or state.get_prep()
    cfg = st.session_state["result"].cfg if st.session_state.get("result") else st.session_state["cfg"]
    d, N, T = prep.X.shape[1], cfg.reservoir_size, prep.idx["train"].stop - cfg.washout
    rows = [("u(t)", f"{d} × 1", "input vector"), ("x(t)", f"{N} × 1", "reservoir state"), ("W_in", f"{N} × {d}", "fixed"),
            ("W", f"{N} × {N}", "fixed, sparse"), ("b", f"{N} × 1", "fixed"), ("[1; u; x]", f"{1 + d + N} × 1", "readout input"),
            ("W_out", f"1 × {1 + d + N}", "trained"), ("X (training)", f"{1 + d + N} × {T:,}", "collected after washout"),
            ("Y (training)", f"1 × {T:,}", "targets"), ("X Xᵀ + λI", f"{1 + d + N} × {1 + d + N}", "solved, not inverted")]
    st.dataframe(pd.DataFrame(rows, columns=["Object", "Shape", "Role"]), hide_index=True, width="stretch")
    note("Shapes use your current d (inputs), N (reservoir size) and training length.")


def _esp():
    st.markdown(ESP_TEXT)
    prep = state.get_prep()
    rho = st.slider("Spectral radius ρ", 0.2, 2.0, 0.9, 0.1, key="esp_rho")
    cfg = ESNConfig(reservoir_size=100, spectral_radius=rho, input_scaling=0.5, sparsity=0.9, seq_len=prep.seq_len)
    esn = EchoStateNetwork(prep.X.shape[1], cfg)
    rng = np.random.default_rng(0)
    U = prep.X[:400]
    A = esn.run(U, rng.uniform(-1, 1, 100)); B = esn.run(U, rng.uniform(-1, 1, 100))
    dist = np.linalg.norm(A - B, axis=1) + 1e-16
    chart(V.esp_convergence(dist, rho), "Two copies of the same reservoir start from different random states and receive identical inputs. If the curve falls steadily, the start-up state is forgotten (ESP behaviour). A flat curve means it is not.", key="esp")
    st.write(f"Distance after 400 steps: **{dist[-1]:.2e}** (started at {dist[0]:.2e}).")


def _tiny():
    st.markdown("A reservoir with **2 inputs, 3 neurons and 1 output** so that every number can be checked by hand. Edit any value.")
    a = st.slider("Leaking rate a", 0.1, 1.0, 1.0, 0.1, key="tiny_a")
    c1, c2 = st.columns(2)
    u = np.array(c1.data_editor(pd.DataFrame({"u": [0.65, 0.55]}, index=["temp", "hum"]), key="tu")["u"], float)
    xp = np.array(c2.data_editor(pd.DataFrame({"x(t-1)": [0.10, -0.20, 0.30]}), key="tx")["x(t-1)"], float)
    Win = c1.data_editor(pd.DataFrame([[0.5, -0.3], [0.2, 0.8], [-0.6, 0.4]], columns=["u1", "u2"]), key="tw1").to_numpy(float)
    W = c2.data_editor(pd.DataFrame([[0.2, -0.4, 0.1], [0.3, 0.0, -0.2], [-0.1, 0.5, 0.4]], columns=["x1", "x2", "x3"]), key="tw").to_numpy(float)
    b = np.array(c1.data_editor(pd.DataFrame({"b": [0.1, -0.1, 0.05]}), key="tb")["b"], float)
    Wo = np.array(c2.data_editor(pd.DataFrame([[0.05, 1.0, -0.5, 0.8, 0.3, -0.7]], columns=["bias", "u1", "u2", "x1", "x2", "x3"]), key="to").to_numpy(float))
    # numpy path
    p1, p2 = Win @ u, W @ xp
    z = p1 + p2 + b
    th = np.tanh(z)
    xn = (1 - a) * xp + a * th
    zz = np.concatenate([[1.0], u, xn]); y = float((Wo @ zz).item())
    st.markdown("**Step 1. Input term** $W_{in}u$")
    st.latex(rf"{M(Win, '.2f')}{M(u.reshape(-1, 1), '.2f')}={M(p1.reshape(-1, 1))}")
    st.markdown("**Step 2. Recurrent term** $W\\,x(t-1)$")
    st.latex(rf"{M(W, '.2f')}{M(xp.reshape(-1, 1), '.2f')}={M(p2.reshape(-1, 1))}")
    st.markdown("**Step 3. Add bias** (pre-activation)")
    st.latex(rf"{M(p1.reshape(-1, 1))}+{M(p2.reshape(-1, 1))}+{M(b.reshape(-1, 1), '.2f')}={M(z.reshape(-1, 1))}")
    st.markdown("**Step 4. Apply tanh element-wise**")
    st.latex(r"\tanh(z)=\frac{e^{z}-e^{-z}}{e^{z}+e^{-z}}")
    st.latex(rf"{M(z.reshape(-1, 1))}\;\to\;{M(th.reshape(-1, 1), '.4f')}")
    st.markdown("**Step 5. New reservoir state** (leaky mix)")
    st.latex(rf"x(t)=(1-{a:.1f})\,{M(xp.reshape(-1, 1), '.2f')}+{a:.1f}\,{M(th.reshape(-1, 1), '.4f')}={M(xn.reshape(-1, 1), '.4f')}")
    st.markdown("**Step 6. Output** $\\hat y=W_{out}[1;u;x]$")
    st.latex(rf"{M(Wo, '.2f')}{M(zz.reshape(-1, 1), '.4f')}={y:.4f}")
    # independent verification with plain Python (no NumPy)
    def py():
        zl = [sum(Win[i][j] * u[j] for j in range(2)) + sum(W[i][j] * xp[j] for j in range(3)) + b[i] for i in range(3)]
        xl = [(1 - a) * xp[i] + a * math.tanh(zl[i]) for i in range(3)]
        full = [1.0] + list(u) + xl
        return xl, sum(Wo[0][k] * full[k] for k in range(6))
    xl, yl = py()
    err = max(max(abs(np.array(xl) - xn)), abs(yl - y))
    st.success(f"Verified with an independent pure-Python calculation (math.tanh, loops): maximum difference {err:.1e}.")
    # and against the project's own class
    cfg = ESNConfig(reservoir_size=3, leaking_rate=a)
    m = EchoStateNetwork(2, cfg); m.W_in, m.W, m.b = Win, W, b
    import scipy.sparse as sp; m.W_sparse = sp.csr_matrix(W)
    st.caption(f"Same step through `EchoStateNetwork.step()` from esn_model.py: difference {np.max(np.abs(m.step(xp, u) - xn)):.1e}.")


def _ridge():
    st.markdown("Fit a readout for a one-input toy problem with the formula $W_{out}=YX^\\top(XX^\\top+\\lambda I)^{-1}$. Columns of $X$ are $[1;u]$.")
    df = st.data_editor(pd.DataFrame({"u": [0.0, 0.25, 0.5, 0.75, 1.0], "y": [0.1, 0.35, 0.5, 0.9, 1.05]}), key="rdf", num_rows="fixed")
    lam = st.select_slider("λ", [0.0, 1e-4, 1e-2, 0.1, 1.0, 10.0], 0.1, key="rlam")
    u, y = df["u"].to_numpy(float), df["y"].to_numpy(float)
    X = np.vstack([np.ones_like(u), u]); Y = y.reshape(1, -1)
    XXt = X @ X.T; A = XXt + lam * np.eye(2); XYt = X @ Y.T
    Wt = np.linalg.solve(A, XYt); Wout = Wt.T
    st.latex(rf"X={M(X, '.2f')},\quad Y={M(Y, '.2f')}")
    st.latex(rf"XX^\top={M(XXt)},\quad XX^\top+\lambda I={M(A)}")
    st.latex(rf"XY^\top={M(XYt)}\;\Rightarrow\; W_{{out}}^\top=({M(A)})^{{-1}}{M(XYt)}")
    st.latex(rf"W_{{out}}={M(Wout, '.4f')}")
    Winv = Y @ X.T @ np.linalg.inv(A)
    Aug = np.vstack([X.T, math.sqrt(lam) * np.eye(2)]); yy = np.concatenate([y, [0, 0]])
    Wls = np.linalg.lstsq(Aug, yy, rcond=None)[0]
    st.success(f"Checks: explicit-inverse formula differs by {np.max(np.abs(Winv - Wout)):.1e}; "
               f"an independent augmented least-squares solve differs by {np.max(np.abs(Wls - Wout.ravel())):.1e}.")
    st.write(f"Fitted line: ŷ = {Wout[0, 0]:.4f} + {Wout[0, 1]:.4f}·u. In the real ESN the same solve is used, with a matrix of size (1+d+N). It is solved with `scipy.linalg.solve` instead of a matrix inverse because that is faster and numerically safer.")


def render():
    state.init()
    page_header("sigma", "Mathematical lab", "Every equation of the ESN, with numbers you can verify")
    t = st.tabs(["Equations", "Dimensions", "Echo State Property", "Numerical example", "Ridge readout", "Hyper-parameters"])
    with t[0]: _equations()
    with t[1]: _dimensions()
    with t[2]: _esp()
    with t[3]: _tiny()
    with t[4]: _ridge()
    with t[5]: st.dataframe(pd.DataFrame(HYPERPARAMETERS, columns=["Hyper-parameter", "Meaning and effect"]), hide_index=True, width="stretch")
