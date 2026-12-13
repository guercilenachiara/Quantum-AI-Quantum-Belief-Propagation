"""Fisher information of the read-out and comparison of estimators of the posterior mean."""

import numpy as np
import pennylane as qml

from .amplification import amplified_success, optimal_iterations
from .encoding import prepare
from .grid import Grid, equality_closed, gaussian_probs


# Fisher information

def classical_fisher(probs, theta, eps=1e-4, tol=1e-14):
    """Classical Fisher information; `probs` maps theta to a probability vector."""
    p = np.asarray(probs(theta), dtype=float)
    dp = (np.asarray(probs(theta + eps)) - np.asarray(probs(theta - eps))) / (2 * eps)
    ok = p > tol
    return float(np.sum(dp[ok] ** 2 / p[ok]))


def quantum_fisher(state, theta, eps=1e-4):
    """Quantum Fisher information of a pure state; `state` maps theta to a state vector."""
    psi = np.asarray(state(theta), dtype=complex)
    dpsi = (np.asarray(state(theta + eps)) - np.asarray(state(theta - eps))) / (2 * eps)
    return float(4 * np.real(np.vdot(dpsi, dpsi) - abs(np.vdot(psi, dpsi)) ** 2))


def cramer_rao(fisher, samples):
    """Smallest standard deviation of an unbiased estimator."""
    return 1.0 / np.sqrt(samples * fisher)


# message states

def message_state(m, v, grid: Grid, encoding="grover_rudolph"):
    """State vector of the circuit that loads N(m, v)."""
    dev = qml.device("default.qubit", wires=grid.n)

    @qml.qnode(dev)
    def circuit():
        prepare(gaussian_probs(m, v, *grid), list(range(grid.n)), encoding)
        return qml.state()

    return np.asarray(circuit())


def phase_message_state(theta, p, grid: Grid):
    """Counter-example: the parameter is in the phases, so a basis measurement does not see it (F_C = 0)."""
    return np.sqrt(np.asarray(p, dtype=float)) * np.exp(1j * theta * grid.points)


# the equality node

def equality_outcomes(px, py, k=0):
    """Outcome probabilities of one run with k Grover iterations; the last entry is a discarded run."""
    prod = np.asarray(px, dtype=float) * np.asarray(py, dtype=float)
    p_succ = prod.sum()
    keep = p_succ if k == 0 else amplified_success(p_succ, k)
    return np.append(keep * prod / p_succ, 1.0 - keep)


def full_measurement_outcomes(px, py):
    """Outcome probabilities when both registers are read: one sample of each message per run."""
    return np.outer(px, py).ravel()


# estimators of the posterior mean

def histogram_product_mean(counts_x, counts_y, grid: Grid):
    """Posterior mean from the product of the two histograms (no assumption on the shape)."""
    prod = np.asarray(counts_x, dtype=float) * np.asarray(counts_y, dtype=float)
    if prod.sum() == 0:
        return np.nan
    return float(np.sum(prod * grid.points) / prod.sum())


def gaussian_plugin_mean(samples_x, samples_y):
    """Posterior mean from the closed form on the sample means and variances."""
    return equality_closed(np.mean(samples_x), np.var(samples_x, ddof=1),
                           np.mean(samples_y), np.var(samples_y, ddof=1))[0]


def posterior_mean_rms(px, py, grid: Grid, budget, reps, rng, k=None):
    """RMS error of four estimators with the same number of applications of U.

    An amplified run counts 2k + 1 (k=None: optimal k). Returns {name: (rms, fraction of failed runs)}.
    """
    px, py = np.asarray(px, float) / np.sum(px), np.asarray(py, float) / np.sum(py)
    s = grid.points
    post = px * py
    p_succ = post.sum()
    post = post / p_succ
    target = float(np.sum(post * s))
    if k is None:
        k = optimal_iterations(p_succ)
    p_kept = amplified_success(p_succ, k)
    runs_amp = budget // (2 * k + 1)

    def kept_mean(n_kept):
        if n_kept == 0:
            return np.nan
        return float(np.dot(rng.multinomial(n_kept, post), s) / n_kept)

    est = {"post-selection": [], "amplified": [], "histogram product": [], "gaussian plug-in": []}
    for _ in range(reps):
        est["post-selection"].append(kept_mean(rng.binomial(budget, p_succ)))
        est["amplified"].append(kept_mean(rng.binomial(runs_amp, p_kept)))
        cx, cy = rng.multinomial(budget, px), rng.multinomial(budget, py)
        est["histogram product"].append(histogram_product_mean(cx, cy, grid))
        est["gaussian plug-in"].append(gaussian_plugin_mean(np.repeat(s, cx), np.repeat(s, cy)))
    out = {}
    for name, e in est.items():
        e = np.asarray(e)
        failed = float(np.mean(np.isnan(e)))
        rms = float(np.sqrt(np.nanmean((e - target) ** 2))) if failed < 1 else np.nan
        out[name] = (rms, failed)
    out["iterations"] = k
    return out
