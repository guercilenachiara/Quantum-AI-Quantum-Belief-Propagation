"""Kalman filter of the paper: x_t = x_{t-1} + u_t, u_t ~ N(4, 0.01), y_t ~ N(x_t, 2), x_0 ~ N(1, 0.5)."""

import numpy as np

from .grid import Grid, addition_closed, decode, equality_closed, gaussian_probs, grid_around
from .amplification import amplified_equality_node
from .chain import Window, step_kraus
from .nodes import addition_node, equality_node
from .shots import sample_node

# Parameters of the paper's example
M0, V0 = 1.0, 0.5        # prior
MU_U, VAR_U = 4.0, 0.01  # driving force
VAR_Y = 2.0              # observation noise


class FilterFailure(RuntimeError):
    """Too few shots kept to estimate the posterior."""


def simulate_car(steps, rng, outliers=None, m0=M0, mu_u=MU_U, var_u=VAR_U, var_y=VAR_Y):
    """Simulate positions and observations. `outliers` maps a step (from 1) to an offset added to y."""
    outliers = outliers or {}
    xs, ys = [], []
    x = m0
    for t in range(1, steps + 1):
        x = x + rng.normal(mu_u, np.sqrt(var_u))
        y = x + rng.normal(0.0, np.sqrt(var_y)) + outliers.get(t, 0.0)
        xs.append(x)
        ys.append(y)
    return np.array(xs), np.array(ys)


def kalman_closed(ys, m0=M0, v0=V0, mu_u=MU_U, var_u=VAR_U, var_y=VAR_Y):
    """Closed-form filter: list of (mean, variance) after each step."""
    m, v = m0, v0
    out = []
    for y in ys:
        m, v = addition_closed(m, v, mu_u, var_u)   # predict
        m, v = equality_closed(m, v, y, var_y)      # update
        out.append((m, v))
    return out


def centered_grid(m, v, delta, width=5.0, max_qubits=10):
    """Smallest grid with spacing `delta` that covers m +/- width standard deviations."""
    points_needed = 2 * width * np.sqrt(v) / delta + 1
    n = int(np.ceil(np.log2(max(points_needed, 2))))
    if n > max_qubits:
        raise ValueError(f"{n} qubits needed for this spacing; raise delta or max_qubits")
    return Grid(m - 0.5 * delta * (2**n - 1), delta, n)


def predict_grids(m, v, mu_u, var_u, points_per_sd=1.5, width=5.0, max_qubits=10):
    """Grids for the addition node; the narrower message sets the common spacing."""
    delta = min(np.sqrt(v), np.sqrt(var_u)) / points_per_sd
    return (centered_grid(m, v, delta, width, max_qubits),
            centered_grid(mu_u, var_u, delta, width, max_qubits))


def update_grid(m_pred, v_pred, y, var_y, n_qubits, width=5.0):
    """Common grid for the equality node, centred between prediction and observation."""
    return grid_around(0.5 * (m_pred + y), max(v_pred, var_y), n_qubits, width=width)


def kalman_step(m, v, y, mu_u=MU_U, var_u=VAR_U, var_y=VAR_Y, n_update=6,
                shots=None, rng=None, encoding="stateprep", points_per_sd=1.5, amplify=False):
    """One step: addition node, decode, re-encode, equality node, decode.

    shots=None uses the exact probabilities. amplify=True uses amplitude amplification in the update.
    """
    if shots is not None and rng is None:
        rng = np.random.default_rng()

    # 1. predict
    gx, gu = predict_grids(m, v, mu_u, var_u, points_per_sd)
    px, pu = gaussian_probs(m, v, *gx), gaussian_probs(mu_u, var_u, *gu)
    p_pred, g_pred = addition_node(px, gx, pu, gu, encoding=encoding)
    if shots is not None:
        p_pred, _ = sample_node(p_pred, shots, rng)
    m_pred, v_pred = decode(p_pred, *g_pred)

    # 2. update
    g_upd = update_grid(m_pred, v_pred, y, var_y, n_update)
    p_prior = gaussian_probs(m_pred, v_pred, *g_upd)
    p_lik = gaussian_probs(y, var_y, *g_upd)
    if amplify:
        amp_encoding = "matrix" if encoding == "stateprep" else encoding   # same state, faster
        amp = amplified_equality_node(p_prior, p_lik, g_upd, encoding=amp_encoding)
        p_post, p_succ, p_kept = amp["pz"], amp["p_succ"], amp["p_kept"]
        iterations = amp["iterations"]
    else:
        p_post, p_succ = equality_node(p_prior, p_lik, g_upd, encoding=encoding)
        p_kept, iterations = p_succ, 0
    n_kept = None
    if shots is not None:
        p_post, n_kept = sample_node(p_post, shots, rng, p_kept)
        if n_kept < 2:
            raise FilterFailure(f"{n_kept} shot(s) kept in the equality node: no estimate of the "
                                "variance; increase shots")
    m_post, v_post = decode(p_post, *g_upd)
    if v_post <= 0:
        raise FilterFailure("all kept shots fell on one grid point: zero variance; increase shots")

    return {
        "prediction": (m_pred, v_pred),
        "posterior": (m_post, v_post),
        "p_succ": p_succ,             # fraction of kept shots of the plain equality node
        "p_kept": p_kept,             # fraction actually kept (= p_succ without amplification)
        "iterations": iterations,     # Grover iterations k (0 without amplification)
        "u_calls": 2 * iterations + 1,  # applications of the equality circuit U per run
        "kept_shots": n_kept,
        "qubits": {"predict": gx.n + gu.n + max(gx.n, gu.n) + 1, "update": 2 * n_update},
        "grids": {"x": gx, "u": gu, "prediction": g_pred, "update": g_upd},
    }


def kalman_hybrid(ys, m0=M0, v0=V0, **step_kwargs):
    """Filter over several observations, decoding between the nodes."""
    m, v = m0, v0
    out = []
    for y in ys:
        step = kalman_step(m, v, y, **step_kwargs)
        m, v = step["posterior"]
        out.append(step)
    return out


def kalman_fully_quantum(ys, n_qubits=7, m0=M0, v0=V0, mu_u=MU_U, var_u=VAR_U, var_y=VAR_Y, points_per_sd=1.5,
                         u_width=5.0):
    """Filter without decoding between the nodes (in-place adder and ancilla update).

    trace_outside is the largest probability near the edge of the window: it must be negligible.
    """
    delta = np.sqrt(var_u) / points_per_sd
    gx = Grid(m0 - 0.5 * delta * (2**n_qubits - 1), delta, n_qubits)
    gu = centered_grid(mu_u, var_u, delta, u_width)
    px, pu = gaussian_probs(m0, v0, *gx), gaussian_probs(mu_u, var_u, *gu)
    rho = np.outer(np.sqrt(px), np.sqrt(px)).astype(complex)
    window = Window(gx)
    posterior, p_step, outside = [], [], 0.0
    for y in ys:
        window.advance(gu)
        s = window.points
        lik = np.exp(-((s - y) ** 2) / (2 * var_y))
        K = step_kraus(pu, lik, n_qubits, gu.n)
        rho = sum(k @ rho @ k.conj().T for k in K)
        p = np.real(np.diagonal(rho)).copy()
        p_step.append(float(p.sum()))
        rho, p = rho / p.sum(), p / p.sum()
        mean = float(np.sum(p * s))
        posterior.append((mean, float(np.sum(p * (s - mean) ** 2))))
        edge = 2**n_qubits / 16
        rank = (np.arange(2**n_qubits) - window.offset) % 2**n_qubits
        outside = max(outside, float(p[(rank < edge) | (rank >= 2**n_qubits - edge)].sum()))
    return {"posterior": posterior, "p_step": p_step, "p_total": list(np.cumprod(p_step)),
            "qubits": n_qubits + gu.n + 1, "trace_outside": outside}
