"""Shot analysis. Finite shots are simulated with a multinomial (checked against the circuits in notebook 04)."""

import numpy as np

from .grid import decode


def sample_probs(p, shots, rng):
    """Empirical distribution from `shots` samples of p."""
    p = np.asarray(p, dtype=float)
    counts = rng.multinomial(shots, p / p.sum())
    return counts / shots


def sample_node(p_out, shots, rng, p_succ=1.0):
    """Simulate `shots` runs of a node that keeps a fraction p_succ. Returns (distribution, n_kept)."""
    n_kept = int(rng.binomial(shots, p_succ)) if p_succ < 1.0 else int(shots)
    if n_kept == 0:
        return None, 0
    return sample_probs(p_out, n_kept, rng), n_kept


def shot_estimates(p_out, grid, shots, reps, rng, p_succ=1.0):
    """Decoded (mean, variance) of `reps` runs; NaN when fewer than 2 shots are kept."""
    out = np.full((reps, 2), np.nan)
    for r in range(reps):
        p_hat, n_kept = sample_node(p_out, shots, rng, p_succ)
        if n_kept >= 2:
            out[r] = decode(p_hat, *grid)
    return out


def rms_error(p_exact, grid, reference, shot_list, reps, rng, p_succ=1.0):
    """RMS error of the mean and of the variance for each number of shots.

    Returns (rms_mean, rms_var, failed), where failed is the fraction of runs without an estimate.
    """
    m_ref, v_ref = reference
    rms_mean, rms_var, failed = [], [], []
    for shots in shot_list:
        est = shot_estimates(p_exact, grid, shots, reps, rng, p_succ)
        ok = ~np.isnan(est[:, 0])
        failed.append(1.0 - ok.mean())
        rms_mean.append(np.sqrt(np.mean((est[ok, 0] - m_ref) ** 2)) if ok.any() else np.nan)
        rms_var.append(np.sqrt(np.mean((est[ok, 1] - v_ref) ** 2)) if ok.any() else np.nan)
    return np.array(rms_mean), np.array(rms_var), np.array(failed)
