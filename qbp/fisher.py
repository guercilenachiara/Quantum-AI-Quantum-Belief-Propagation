"""Extension: Fisher information of the read-out (Lecture 11, "Quantum Advantage?").

Three questions about how much a measurement of a node can tell us:

1. Is the computational-basis measurement the best one? Compare the classical Fisher information F_C
   of the measured probabilities with the quantum Fisher information F_Q of the state (the most any
   measurement can give). For real amplitudes sqrt(p_i) the two are equal.
2. Cramer-Rao: with N samples, an unbiased estimator has variance >= 1 / (N F).
3. Where does the information of the equality node go: into the kept shots, into the count of kept
   shots, or into the discarded shots?

Derivatives are central finite differences, so every function takes a callable theta -> probabilities
(or theta -> state vector).
"""

import numpy as np
import pennylane as qml

from .amplification import amplified_success, optimal_iterations
from .encoding import prepare
from .grid import Grid, decode, equality_closed, gaussian_probs


# ---------------------------------------------------------------- Fisher information

def classical_fisher(probs, theta, eps=1e-4, tol=1e-14):
    """F_C(theta) = sum_k (d p_k / d theta)^2 / p_k for a callable theta -> probability vector."""
    p = np.asarray(probs(theta), dtype=float)
    dp = (np.asarray(probs(theta + eps)) - np.asarray(probs(theta - eps))) / (2 * eps)
    ok = p > tol
    return float(np.sum(dp[ok] ** 2 / p[ok]))


def quantum_fisher(state, theta, eps=1e-4):
    """F_Q(theta) = 4 (<d psi|d psi> - |<psi|d psi>|^2) for a callable theta -> pure state vector."""
    psi = np.asarray(state(theta), dtype=complex)
    dpsi = (np.asarray(state(theta + eps)) - np.asarray(state(theta - eps))) / (2 * eps)
    return float(4 * np.real(np.vdot(dpsi, dpsi) - abs(np.vdot(psi, dpsi)) ** 2))


def cramer_rao(fisher, samples):
    """Smallest standard deviation of an unbiased estimator from `samples` samples: 1 / sqrt(N F)."""
    return 1.0 / np.sqrt(samples * fisher)


# ---------------------------------------------------------------- message states

def message_state(m, v, grid: Grid, encoding="grover_rudolph"):
    """State vector of the circuit that loads N(m, v) on `grid` (amplitudes sqrt(p_i), real)."""
    dev = qml.device("default.qubit", wires=grid.n)

    @qml.qnode(dev)
    def circuit():
        prepare(gaussian_probs(m, v, *grid), list(range(grid.n)), encoding)
        return qml.state()

    return np.asarray(circuit())


def phase_message_state(theta, p, grid: Grid):
    """Counter-example: fixed amplitudes sqrt(p_i) and the parameter in the phases, e^{i theta s_i}.

    The information about theta is in the state (F_Q = 4 Var(s)) but a computational-basis measurement
    sees only |amplitude|^2 = p_i, which does not depend on theta (F_C = 0), as R_z(theta)|+> in the lecture.
    """
    return np.sqrt(np.asarray(p, dtype=float)) * np.exp(1j * theta * grid.points)


# ---------------------------------------------------------------- the equality node

def equality_outcomes(px, py, k=0):
    """Probabilities of the outcomes of one run of the equality node with k Grover iterations.

    Entries 0 .. 2^n - 1: the run is kept and the x register reads i. Last entry: the run is discarded.
    Without amplification (k = 0) a run is kept with probability p_succ; with k iterations with
    sin^2((2k + 1) theta); the kept shots always follow px py / p_succ.
    """
    prod = np.asarray(px, dtype=float) * np.asarray(py, dtype=float)
    p_succ = prod.sum()
    keep = p_succ if k == 0 else amplified_success(p_succ, k)
    return np.append(keep * prod / p_succ, 1.0 - keep)


def full_measurement_outcomes(px, py):
    """Probabilities of (i, j) when both registers of the plain equality circuit are read.

    The y register holds i XOR j, so reading both registers gives i and j: one independent sample of
    each message per run, whatever the outcome of the comparison.
    """
    return np.outer(px, py).ravel()


# ---------------------------------------------------------------- estimators of the posterior mean

def histogram_product_mean(counts_x, counts_y, grid: Grid):
    """Posterior mean from samples of both messages, without assuming a shape: the product of the two
    histograms, normalized (equivalent to matching every sample of x with every sample of y)."""
    prod = np.asarray(counts_x, dtype=float) * np.asarray(counts_y, dtype=float)
    if prod.sum() == 0:
        return np.nan
    return float(np.sum(prod * grid.points) / prod.sum())


def gaussian_plugin_mean(samples_x, samples_y):
    """Posterior mean assuming both messages are Gaussian: sample means and variances in the closed form."""
    return equality_closed(np.mean(samples_x), np.var(samples_x, ddof=1),
                           np.mean(samples_y), np.var(samples_y, ddof=1))[0]


def posterior_mean_rms(px, py, grid: Grid, budget, reps, rng, k=None):
    """RMS error of four estimators of the posterior mean, for the same budget of runs of U.

    budget = number of applications of the equality circuit U (two message loads and n CNOT).
      post-selection     budget runs, keep the shots with y = 0, average them;
      amplified          budget / (2k + 1) runs with k Grover iterations, same estimator;
      histogram product  budget runs, read both registers, histogram_product_mean;
      gaussian plug-in   budget runs, read both registers, gaussian_plugin_mean.
    k=None uses the optimal number of iterations. Returns {name: (rms, fraction of failed estimates)}.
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
