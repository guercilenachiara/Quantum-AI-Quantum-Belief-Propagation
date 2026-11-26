"""Shot analysis (notebook section 6).

Measuring a register `shots` times is the same as drawing `shots` samples from its
exact distribution, so finite-shot estimates can be simulated with a multinomial.

Owner: person C.
"""

import numpy as np

from .grid import decode


def sample_probs(p, shots, rng):
    """Empirical distribution from `shots` measurements of a register with probabilities p."""
    p = np.asarray(p, dtype=float)
    counts = rng.multinomial(shots, p / p.sum())
    return counts / shots


def rms_error(p_exact, grid, reference, shot_list, reps, rng, p_succ=1.0):
    """RMS error of the decoded (mean, variance) against `reference` for each number of shots.

    If a node keeps only a fraction p_succ of the shots, only the kept shots count.

    TODO (person C). Returns arrays (rms_mean, rms_var) with one entry per element of shot_list.
    """
    raise NotImplementedError
