"""Extension: amplitude amplification for the equality node.

The equality node (qbp.nodes.equality_circuit) prepares

    U|0> = sin(theta) |good> + cos(theta) |bad>,     sin^2(theta) = p_succ,

where |good> means "the y register reads 0" (the two registers agree) and p_succ = sum_i px(i) py(i).
Without amplification only a fraction p_succ of the shots is kept, so a kept shot costs on average
1 / p_succ runs of U.

One Grover iteration

    G = U (I - 2|0><0|) U^dagger O,     O = I - 2 |y = 0><y = 0|   (sign flip of the good part)

rotates the state by 2 theta towards |good>, so after k iterations

    P(good) = sin^2((2k + 1) theta).

With k* ~ pi / (4 theta) ~ pi / (4 sqrt(p_succ)) iterations almost every shot is kept. The good part
only changes its weight, not its shape, so the kept shots still measure px py / p_succ: the node's
output is unchanged.

Cost: each iteration applies U twice more (U^dagger and U), so a run applies U 2k + 1 times.

See the PennyLane demo "Intro to amplitude amplification" (demos/03) and G. H. Low, T. J. Yoder,
I. L. Chuang, "Quantum inference on Bayesian networks", PRA 89, 062315 (2014).
"""

import numpy as np
import pennylane as qml

from .encoding import grover_rudolph_gray
from .grid import Grid
from .nodes import equality_circuit

ENCODINGS = ("matrix", "stateprep", "grover_rudolph")


def load_matrix(p):
    """Unitary (2^n x 2^n) of the Grover-Rudolph circuit that loads p, computed once.

    Its first column is sqrt(p), so applying it to |0> gives the same state as every other encoding.
    Used by encoding="matrix" to simulate the many loads of an amplified node quickly.
    """
    p = np.asarray(p, dtype=float)
    n = int(np.log2(len(p)))
    return qml.matrix(grover_rudolph_gray, wire_order=range(n))(p / p.sum(), range(n))


def _equality_u(px, py, n, encoding, mats):
    """U = (load x) (load y) (CNOT x -> y), with the loads as precomputed matrices if mats is given."""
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
    """Fraction of kept shots after k Grover iterations: sin^2((2k + 1) theta)."""
    return np.sin((2 * k + 1) * grover_angle(p_succ)) ** 2


def optimal_iterations(p_succ):
    """Number of iterations that maximizes the fraction of kept shots.

    (2k + 1) theta should be as close as possible to pi / 2, so k* = round(pi / (4 theta) - 1/2).
    """
    if not 0 < p_succ <= 1:
        raise ValueError("p_succ must be in (0, 1]")
    return max(0, int(np.round(np.pi / (4 * grover_angle(p_succ)) - 0.5)))


def applications_per_kept_shot(p_succ, k=None):
    """Average number of applications of U (= pairs of message loads) per kept shot.

    One run applies U 2k + 1 times and is kept with probability sin^2((2k + 1) theta).
    k = 0: 1 / p_succ (plain post-selection). k = None: the optimal k*, about pi / (2 sqrt(p_succ)).
    """
    if k is None:
        k = optimal_iterations(p_succ)
    return (2 * k + 1) / amplified_success(p_succ, k)


def _flip_zero(wires, fast):
    """I - 2|0...0><0...0| on `wires`.

    fast=False: qml.FlipSign (what is decomposed to count gates).
    fast=True:  the same operator as X on all wires, then H . MultiControlledX . H on the last wire
                (a multi-controlled Z), then X again; the simulator has fast kernels for these gates.
    """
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
    """Equality node followed by k Grover iterations, on wires 0..n-1 (x) and n..2n-1 (y).

    encoding="matrix"          each load is a precomputed QubitUnitary and each reflection uses gates the
                               simulator applies quickly (fast to simulate);
    encoding="stateprep"       as in qbp.nodes (slow here: U^dagger is decomposed at every iteration);
    encoding="grover_rudolph"  explicit RY / CNOT gates, to count gates or add noise.
    All three prepare the same state, so the results are the same.
    """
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
    """Equality node with amplitude amplification.

    iterations=None uses the optimal number k*, computed from p_succ = sum_i px(i) py(i). The
    messages are known when the node is built (they are loaded by the circuit), so p_succ can be
    computed classically beforehand, in O(2^n) operations.

    Returns a dict with
        pz         output message (the kept shots' distribution, read from the circuit),
        p_kept     fraction of kept shots with amplification,
        p_succ     fraction of kept shots without amplification,
        iterations number of Grover iterations k,
        u_calls    applications of U per run (2k + 1).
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
