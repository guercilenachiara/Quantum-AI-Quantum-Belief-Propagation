"""Amplitude amplification of the equality node.

The good part is "y register = 0", with sin^2(theta) = p_succ. After k Grover iterations a shot is kept
with probability sin^2((2k + 1) theta). One run applies the equality circuit U 2k + 1 times.
"""

import numpy as np
import pennylane as qml

from .encoding import grover_rudolph_gray
from .grid import Grid
from .nodes import equality_circuit

ENCODINGS = ("matrix", "stateprep", "grover_rudolph")


def load_matrix(p):
    """Grover-Rudolph circuit as a matrix, to simulate many loads quickly."""
    p = np.asarray(p, dtype=float)
    n = int(np.log2(len(p)))
    return qml.matrix(grover_rudolph_gray, wire_order=range(n))(p / p.sum(), range(n))


def _equality_u(px, py, n, encoding, mats):
    """The equality circuit U; uses the precomputed matrices if given."""
    if mats is None:
        equality_circuit(px, py, n, encoding)
        return
    xw, yw = list(range(n)), list(range(n, 2 * n))
    qml.QubitUnitary(mats[0], wires=xw)
    qml.QubitUnitary(mats[1], wires=yw)
    for a, b in zip(xw, yw):
        qml.CNOT(wires=[a, b])


def grover_angle(p_succ):
    """theta with sin^2(theta) = p_succ."""
    return np.arcsin(np.sqrt(p_succ))


def amplified_success(p_succ, k):
    """Fraction of kept shots after k iterations."""
    return np.sin((2 * k + 1) * grover_angle(p_succ)) ** 2


def optimal_iterations(p_succ):
    """Number of iterations that maximizes the fraction of kept shots."""
    if not 0 < p_succ <= 1:
        raise ValueError("p_succ must be in (0, 1]")
    return max(0, int(np.round(np.pi / (4 * grover_angle(p_succ)) - 0.5)))


def applications_per_kept_shot(p_succ, k=None):
    """Average number of applications of U per kept shot (k=None: optimal k)."""
    if k is None:
        k = optimal_iterations(p_succ)
    return (2 * k + 1) / amplified_success(p_succ, k)


def _flip_zero(wires, fast):
    """I - 2|0...0><0...0|. fast=True uses gates that the simulator applies quickly."""
    wires = list(wires)
    if not fast:
        qml.FlipSign([0] * len(wires), wires=wires)
        return
    for w in wires:
        qml.PauliX(wires=w)
    qml.Hadamard(wires=wires[-1])
    qml.MultiControlledX(wires=wires)
    qml.Hadamard(wires=wires[-1])
    for w in wires:
        qml.PauliX(wires=w)


def amplified_equality_circuit(px, py, n, k, encoding="matrix"):
    """Equality circuit followed by k Grover iterations."""
    if encoding not in ENCODINGS:
        raise ValueError(f"unknown encoding {encoding!r}; choose one of {ENCODINGS}")
    fast = encoding == "matrix"
    mats = (load_matrix(px), load_matrix(py)) if fast else None
    xw, yw = list(range(n)), list(range(n, 2 * n))
    allw = xw + yw
    _equality_u(px, py, n, encoding, mats)                   # U|0>
    for _ in range(k):
        _flip_zero(yw, fast)                                 # O: flip the sign of the good part
        qml.adjoint(_equality_u)(px, py, n, encoding, mats)  # U^dagger
        _flip_zero(allw, fast)                               # I - 2|0><0| (up to a global sign)
        _equality_u(px, py, n, encoding, mats)               # U
    return xw, yw


def amplified_equality_node(px, py, grid: Grid, iterations=None, encoding="matrix"):
    """Equality node with amplitude amplification (iterations=None: optimal k).

    Returns a dict with pz, p_kept, p_succ, iterations and u_calls (applications of U per run).
    """
    px, py = np.asarray(px, dtype=float), np.asarray(py, dtype=float)
    n = grid.n
    if len(px) != 2**n or len(py) != 2**n:
        raise ValueError("both messages must live on the same grid of 2**n points")
    p_succ = float(np.sum((px / px.sum()) * (py / py.sum())))
    if p_succ <= 0:
        raise ValueError("the two messages do not overlap on the grid: p_succ = 0")
    k = optimal_iterations(p_succ) if iterations is None else int(iterations)

    dev = qml.device("default.qubit", wires=2 * n)

    @qml.qnode(dev)
    def circuit():
        xw, yw = amplified_equality_circuit(px, py, n, k, encoding)
        return qml.probs(wires=xw + yw)

    joint = circuit().reshape(2**n, 2**n)       # joint[i, j]: x register = i, y register = j
    kept = joint[:, 0]                          # y register reads 0
    p_kept = float(kept.sum())
    return {"pz": kept / p_kept, "p_kept": p_kept, "p_succ": p_succ,
            "iterations": k, "u_calls": 2 * k + 1}
