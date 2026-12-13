"""Echo State Network implemented directly with NumPy.

    x(t)     = (1 - a) x(t-1) + a * tanh(W_in u(t) + W x(t-1) + b)     (a = 1 -> plain ESN)
    y_hat(t) = W_out [1; u(t); x(t)]
    W_out    = Y X^T (X X^T + lambda I)^-1        (solved with a linear solver, no explicit inverse)

W_in, W and b are random and FIXED. Only W_out is learned (ridge readout, no back-propagation).
"""
import json
import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import eigs
from scipy.linalg import solve as la_solve
from config import ESNConfig


def spectral_radius(W) -> float:
    """Largest absolute eigenvalue of W."""
    n = W.shape[0]
    if sp.issparse(W):
        if n > 600:
            return float(np.abs(eigs(W.astype(float), k=1, which="LM", return_eigenvectors=False)[0]))
        W = W.toarray()
    return float(np.max(np.abs(np.linalg.eigvals(W)))) if W.size else 0.0


class EchoStateNetwork:
    def __init__(self, n_inputs: int, cfg: ESNConfig):
        self.cfg, self.n_inputs, self.N = cfg, n_inputs, cfg.reservoir_size
        rng = np.random.default_rng(cfg.seed)
        N = self.N
        # input weights: uniform in [-1,1] scaled by input_scaling (fixed)
        self.W_in = rng.uniform(-1, 1, (N, n_inputs)) * cfg.input_scaling
        self.b = rng.uniform(-1, 1, N) * cfg.bias_scaling
        # sparse recurrent weights: keep a (1 - sparsity) fraction, then rescale to the target spectral radius
        mask = rng.random((N, N)) >= cfg.sparsity
        W = rng.uniform(-1, 1, (N, N)) * mask
        rho = spectral_radius(W)
        if rho < 1e-12:                                # degenerate (too sparse): add a ring so rho > 0
            W = np.roll(np.eye(N), 1, axis=1)
            rho = 1.0
        self.W_raw_radius = rho
        self.W = W * (cfg.spectral_radius / rho)
        self.W_sparse = sp.csr_matrix(self.W)
        self.W_out = None

    # ---------------------------------------------------------------- reservoir dynamics
    def step(self, x_prev, u):
        a = self.cfg.leaking_rate
        pre = self.W_in @ u + self.W_sparse @ x_prev + self.b
        return (1 - a) * x_prev + a * np.tanh(pre)

    def run(self, U, x0=None):
        """Drive the reservoir with the whole input sequence U (T, d); returns states (T, N)."""
        T, a = len(U), self.cfg.leaking_rate
        drive = U @ self.W_in.T + self.b
        x = np.zeros(self.N) if x0 is None else x0.copy()
        S = np.empty((T, self.N))
        Wsp = self.W_sparse
        for t in range(T):
            x = (1 - a) * x + a * np.tanh(drive[t] + Wsp @ x)
            S[t] = x
        return S

    # ---------------------------------------------------------------- readout
    @staticmethod
    def design_matrix(U, S):
        """X with shape (1 + d + N, T): each column is [1; u(t); x(t)]."""
        return np.vstack([np.ones(len(U)), U.T, S.T])

    def fit_readout(self, U, S, Y, washout=None, ridge_lambda=None):
        w = self.cfg.washout if washout is None else washout
        lam = self.cfg.ridge_lambda if ridge_lambda is None else ridge_lambda
        X = self.design_matrix(U[w:], S[w:])               # (1+d+N, T')
        Yr = np.asarray(Y[w:], float).reshape(1, -1)        # (1, T')
        A = X @ X.T + lam * np.eye(X.shape[0])
        # W_out = Y X^T A^-1  <=>  A W_out^T = X Y^T  (A symmetric): solve, never invert
        try:
            Wt = la_solve(A, X @ Yr.T, assume_a="pos")
        except Exception:                                   # noqa: BLE001
            Wt = np.linalg.lstsq(A, X @ Yr.T, rcond=None)[0]
        self.W_out = Wt.T                                   # (1, 1+d+N)
        return self.W_out

    def readout(self, U, S):
        return (self.W_out @ self.design_matrix(U, S)).ravel()

    # ---------------------------------------------------------------- persistence
    def save(self, path, extra=None):
        extra = extra or {}
        np.savez_compressed(path, W_in=self.W_in, W=self.W, b=self.b, W_out=self.W_out,
                            n_inputs=self.n_inputs, cfg=json.dumps(self.cfg.to_dict()),
                            **{k: (json.dumps(v) if isinstance(v, (dict, list, str)) else v)
                               for k, v in extra.items()})

    @classmethod
    def load(cls, path):
        z = np.load(path, allow_pickle=False)
        cfg = ESNConfig(**json.loads(str(z["cfg"])))
        m = cls(int(z["n_inputs"]), cfg)
        m.W_in, m.W, m.b, m.W_out = z["W_in"], z["W"], z["b"], z["W_out"]
        m.W_sparse = sp.csr_matrix(m.W)
        return m, z
