"""qbp: Quantum Gaussian Belief Propagation.

Shared code for the project. Notebooks import from here so that everyone
uses the same version of each node.

    from qbp import grid, nodes, shots
"""

from .grid import (
    Grid,
    grid_points,
    gaussian_probs,
    decode,
    grid_around,
    equality_closed,
    addition_closed,
    scaling_closed,
)
