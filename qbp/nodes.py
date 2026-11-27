"""Belief propagation nodes as quantum circuits.

Every node takes probability vectors on grids and returns the output probabilities
together with the output grid, so nodes can be chained and checked against the
closed-form rules in qbp.grid.

The addition node comes from the starter notebook.

Every node loads its messages through qbp.encoding.prepare and takes an `encoding` argument:
"stateprep" (default, fast) or "grover_rudolph" (explicit RY/CNOT gates). Both give the same
state, so results do not depend on it.
"""

import numpy as np
import pennylane as qml

from .encoding import prepare
from .grid import Grid


def qft_out_adder(x_wires, y_wires, out_wires):
    """|x>|y>|b> -> |x>|y>|b + x + y mod 2^len(out)> with the QFT (Draper) construction.

    Same unitary as qml.OutAdder (checked in demos/02_qft_arithmetic.ipynb and tests/), but with
    O(n^2) controlled phase shifts instead of the ~n 2^n gates of qml.OutAdder's default
    decomposition, so it is also about 10 times faster to simulate.
    """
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
    """Quantum addition node z = x + y (notebook section 2).

    Both grids must have the same spacing delta. Maps |i>|j>|0> -> |i>|j>|i+j>; the output
    register has one extra qubit so i + j never wraps around. Measuring the output register
    gives the convolution of the two messages.

    adder="qft"        hand-built QFT adder (qft_out_adder): O(n^2) gates, fast (default);
    adder="pennylane"  qml.OutAdder, as in the starter notebook. Same unitary.

    Returns (pz, grid_z).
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
    """Scaling node z = a * y (notebook section 3).

    If y takes the grid value s_i = lo + i * delta with probability p_i, then z = a * y
    takes the value a * s_i with the same probability p_i. So the probabilities do not
    change: only the grid does, and no gate is needed. This mirrors the paper, where the
    scaling node moves the neurons' locations and keeps their firing rates.

    For a < 0 the grid is reversed. Two equivalent options:

    * method="relabel": keep the register as it is and use a negative spacing,
      grid_z = (a * lo, a * delta, n). No gates.
    * method="flip": apply X to every qubit, which maps |i> to |2^n - 1 - i> and reverses
      the register, so the grid keeps a positive spacing:
      grid_z = (a * s_max, |a| * delta, n), with s_max the largest point of grid_y.

    For a > 0 both methods are the same relabelling.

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
    """Gates of the equality node on wires 0..n-1 (register x) and n..2n-1 (register y).

    1. Load the two messages: sum_{i,j} sqrt(px(i) py(j)) |i>|j>.
    2. CNOT from every qubit of x to the matching qubit of y: |i>|j> -> |i>|i XOR j>.
       The y register now holds i XOR j, which is 0 exactly when i = j.
    Measuring the y register and keeping the shots where it reads 0 (post-selection)
    leaves sum_i sqrt(px(i) py(i)) |i> in register x, up to normalization.
    """
    xw, yw = list(range(n)), list(range(n, 2 * n))
    prepare(px, xw, encoding)
    prepare(py, yw, encoding)
    for a, b in zip(xw, yw):
        qml.CNOT(wires=[a, b])
    return xw, yw


def equality_node(px, py, grid: Grid, encoding="stateprep"):
    """Equality node z = x = y (notebook section 4): normalized product of two messages.

    Design (post-selection): load x and y in two registers, CNOT x onto y so that the y register
    holds i XOR j, measure y and keep only the shots where it reads 0, i.e. where i = j.
    The kept shots measure register x with probability

        pz(i) = px(i) py(i) / sum_j px(j) py(j),

    which is the equality-node message. The fraction of kept shots is

        p_succ = sum_j px(j) py(j).

    Cost: 2n qubits, two message loads, n CNOT gates; only a fraction p_succ of the shots is usable.

    Both messages must be on the same grid. Returns (pz, p_succ), computed exactly from the
    circuit's output probabilities.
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
    """Equality node with a finite number of shots, as on hardware.

    Runs the circuit `shots` times, measures both registers, keeps the shots where the y register
    reads 0 and histograms register x over the kept shots.

    Returns (pz_estimate, n_kept). pz_estimate is None if no shot was kept.
    """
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
