"""Grids, discretized Gaussians, decoding and closed-form reference updates.

Taken from section 0 of the starter notebook. A message lives on a uniform grid
s_i = lo + i * delta, i = 0, ..., 2**n - 1.
"""

from typing import NamedTuple

import numpy as np


class Grid(NamedTuple):
    """A uniform grid of 2**n points. Unpacks like the notebook's (lo, delta, n) tuple."""

    lo: float
    delta: float
    n: int

    @property
    def points(self):
        return grid_points(self.lo, self.delta, self.n)


def grid_points(lo, delta, n):
    return lo + delta * np.arange(2**n)


def gaussian_probs(m, v, lo, delta, n):
    """Discretized Gaussian N(m, v) on the grid, normalized to sum to 1."""
    s = grid_points(lo, delta, n)
    p = np.exp(-((s - m) ** 2) / (2 * v))
    return p / p.sum()


def decode(p, lo, delta, n):
    """Mean and variance of a distribution on the grid (the paper's decoding step)."""
    s = grid_points(lo, delta, n)
    p = np.asarray(p) / np.sum(p)
    mean = np.sum(p * s)
    var = np.sum(p * (s - mean) ** 2)
    return mean, var


def grid_around(m, v, n, width=4.0):
    """A grid of 2**n points covering m +/- width standard deviations."""
    sd = np.sqrt(v)
    delta = 2 * width * sd / (2**n - 1)
    return Grid(m - width * sd, delta, n)


# Closed-form Gaussian message updates (the paper's reference rules)

def equality_closed(mx, vx, my, vy):
    vz = 1 / (1 / vx + 1 / vy)
    return vz * (mx / vx + my / vy), vz


def addition_closed(mx, vx, my, vy):
    return mx + my, vx + vy


def scaling_closed(a, my, vy):
    return a * my, a**2 * vy
