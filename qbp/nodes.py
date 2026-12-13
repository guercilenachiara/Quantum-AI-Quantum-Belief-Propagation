"""Addition, scaling and equality nodes as quantum circuits."""

import numpy as np
import pennylane as qml

from .encoding import prepare
from .grid import Grid


def qft_out_adder(x_wires, y_wires, out_wires):
    """|x>|y>|b> -> |x>|y>|b + x + y> with the QFT (Draper). Same unitary as qml.OutAdder, fewer gates."""
    qml.QFT(wires=out_wires)
    for reg in (x_wires, y_wires):
        nr = len(reg)
        for j, ow in enumerate(out_wires):
            for i, rw in enumerate(reg):
                angle = 2 * np.pi * 2 ** (nr - 1 - i) / 2 ** (j + 1)
                if not np.isclose(angle % (2 * np.pi), 0):      # multiples of 2 pi do nothing
                    qml.ControlledPhaseShift(angle, wires=[rw, ow])
    qml.adjoint(qml.QFT)(wires=out_wires)


ADDERS = ("qft", "pennylane")


def addition_node(px, grid_x: Grid, py, grid_y: Grid, encoding="stateprep", adder="qft"):
    """z = x + y: the output register gives the convolution of the two messages.

    The two grids must have the same spacing. Returns (pz, grid_z).
    """
    if not np.isclose(grid_x.delta, grid_y.delta):
        raise ValueError("addition_node needs the same grid spacing for x and y")
    if adder not in ADDERS:
        raise ValueError(f"unknown adder {adder!r}; choose one of {ADDERS}")
    nx, ny = grid_x.n, grid_y.n
    n_out = max(nx, ny) + 1
    xw = list(range(nx))
    yw = list(range(nx, nx + ny))
    ow = list(range(nx + ny, nx + ny + n_out))
    dev = qml.device("default.qubit", wires=nx + ny + n_out)

    @qml.qnode(dev)
    def circuit():
        prepare(px, xw, encoding)
        prepare(py, yw, encoding)
        if adder == "qft":
            qft_out_adder(xw, yw, ow)
        else:
            qml.OutAdder(xw, yw, ow)
        return qml.probs(wires=ow)

    grid_z = Grid(grid_x.lo + grid_y.lo, grid_x.delta, n_out)
    return circuit(), grid_z


def scaling_node(a, py, grid_y: Grid, method="flip", encoding="stateprep"):
    """z = a * y: the probabilities stay the same, only the grid changes.

    For a < 0, "flip" reverses the register with X gates and "relabel" uses a negative spacing.
    Returns (pz, grid_z).
    """
    if a == 0:
        raise ValueError("a = 0 gives a point mass at 0 (zero variance); not representable on a grid")
    if method not in ("flip", "relabel"):
        raise ValueError("method must be 'flip' or 'relabel'")

    py = np.asarray(py, dtype=float)
    lo, delta, n = grid_y

    if a > 0 or method == "relabel":
        return py.copy(), Grid(a * lo, a * delta, n)

    # a < 0, method == "flip": reverse the register with X gates
    wires = list(range(n))
    dev = qml.device("default.qubit", wires=n)

    @qml.qnode(dev)
    def circuit():
        prepare(py, wires, encoding)
        for w in wires:
            qml.PauliX(wires=w)
        return qml.probs(wires=wires)

    s_max = lo + delta * (2**n - 1)
    return circuit(), Grid(a * s_max, abs(a) * delta, n)


def equality_circuit(px, py, n, encoding="stateprep"):
    """Load x and y, then CNOT x onto y: the y register holds i XOR j, which is 0 when i = j."""
    xw, yw = list(range(n)), list(range(n, 2 * n))
    prepare(px, xw, encoding)
    prepare(py, yw, encoding)
    for a, b in zip(xw, yw):
        qml.CNOT(wires=[a, b])
    return xw, yw


def equality_node(px, py, grid: Grid, encoding="stateprep"):
    """z = x = y: normalized product of two messages on the same grid.

    Keeps only the outcomes where the y register reads 0. Returns (pz, p_succ).
    """
    px, py = np.asarray(px, dtype=float), np.asarray(py, dtype=float)
    n = grid.n
    if len(px) != 2**n or len(py) != 2**n:
        raise ValueError("both messages must live on the same grid of 2**n points")
    dev = qml.device("default.qubit", wires=2 * n)

    @qml.qnode(dev)
    def circuit():
        xw, yw = equality_circuit(px, py, n, encoding)
        return qml.probs(wires=xw + yw)

    joint = circuit().reshape(2**n, 2**n)       # joint[i, k]: x register = i, y register = k
    kept = joint[:, 0]                          # y register reads 0  <=>  i = j
    p_succ = kept.sum()
    if p_succ <= 0:
        raise ValueError("the two messages do not overlap on the grid: p_succ = 0")
    return kept / p_succ, p_succ


def equality_node_sampled(px, py, grid: Grid, shots, seed=None, encoding="stateprep"):
    """Equality node with a finite number of shots. Returns (pz, n_kept), pz is None if no shot is kept."""
    n = grid.n
    dev = qml.device("default.qubit", wires=2 * n, seed=seed)

    @qml.set_shots(shots)
    @qml.qnode(dev)
    def circuit():
        xw, yw = equality_circuit(px, py, n, encoding)
        return qml.sample(wires=xw + yw)

    samples = np.asarray(circuit()).reshape(shots, 2 * n)
    keep = ~samples[:, n:].any(axis=1)                       # y register reads 0
    x_bits = samples[keep, :n]
    n_kept = int(keep.sum())
    if n_kept == 0:
        return None, 0
    x_values = x_bits @ (2 ** np.arange(n - 1, -1, -1))      # wire 0 is the most significant bit
    counts = np.bincount(x_values, minlength=2**n)
    return counts / n_kept, n_kept
