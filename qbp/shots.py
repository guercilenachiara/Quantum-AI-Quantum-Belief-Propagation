"""Shot analysis (notebook section 6).

Measuring a register `shots` times is the same as drawing `shots` samples from its
exact distribution, so finite-shot estimates can be simulated with a multinomial.
For a node with post-selection, the number of kept shots is binomial(shots, p_succ) and the
kept shots are distributed as the node's output. This is checked against real circuit sampling
in notebooks/04_shots.ipynb.
"""

import numpy as np

from .grid import decode


def sample_probs(p, shots, rng):
    """Empirical distribution from `shots` measurements of a register with probabilities p."""
    p = np.asarray(p, dtype=float)
    counts = rng.multinomial(shots, p / p.sum())
    return counts / shots


def sample_node(p_out, shots, rng, p_succ=1.0):
    """Simulate `shots` runs of a node whose kept shots are distributed as p_out.

    A fraction p_succ of the runs is kept (p_succ = 1 for nodes without post-selection).
    Returns (empirical distribution over the kept shots, number of kept shots).
    The distribution is None if no shot was kept.
    """
    n_kept = int(rng.binomial(shots, p_succ)) if p_succ < 1.0 else int(shots)
    if n_kept == 0:
        return None, 0
    return sample_probs(p_out, n_kept, rng), n_kept


def shot_estimates(p_out, grid, shots, reps, rng, p_succ=1.0):
    """Decoded (mean, variance) from `reps` independent runs of `shots` shots each.

    Returns an array of shape (reps, 2); a row is NaN when the run kept fewer than 2 shots
    (with 0 or 1 kept shot there is no estimate of the variance).
    """
    out = np.full((reps, 2), np.nan)
    for r in range(reps):
        p_hat, n_kept = sample_node(p_out, shots, rng, p_succ)
        if n_kept >= 2:
            out[r] = decode(p_hat, *grid)
    return out


def rms_error(p_exact, grid, reference, shot_list, reps, rng, p_succ=1.0):
    """RMS error of the decoded (mean, variance) against `reference` for each number of shots.

    If a node keeps only a fraction p_succ of the shots, only the kept shots count.
    Runs that kept fewer than 2 shots give no estimate; they are left out of the RMS and
    reported in `failed`.

    Returns (rms_mean, rms_var, failed): arrays with one entry per element of shot_list;
    failed is the fraction of runs without an estimate.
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
