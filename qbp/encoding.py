"""Loading a message into a register with the Grover-Rudolph algorithm.

Reference: A. Falco, D. Falco-Pomares, H. G. Matthies, "A Rigorous and Self-Contained Proof of
the Grover-Rudolph State Preparation Algorithm", arXiv:2601.17930 (2026).

Given probabilities p_0, ..., p_{2^n - 1} on a grid, Grover-Rudolph prepares
sum_k sqrt(p_k) |k> one qubit at a time. Qubit l splits every interval of the previous level in
two halves, with a rotation whose angle is fixed by the mass of the left half:

    cos^2(theta_w) = p(left half of w) / p(w).

Conventions used here:
* wire 0 is the most significant bit (PennyLane's convention), so it makes the first split;
* the paper's rotation R(theta) is qml.RY(2 * theta) (Remark 4.3 of the paper);
* if p(w) = 0 the angle is set to 0, as in the paper.

Two circuits prepare the same state:
* grover_rudolph: one multi-controlled RY per tree node (2^n - 1 rotations, Theorem 2.4);
* grover_rudolph_gray: each level as a uniformly controlled RY, transpiled into RY and CNOT
  with a Gray-code ladder and a Walsh-Hadamard transform of the angles (Section 6). It needs
  2^n - 1 RY and 2^n - 2 CNOT gates and no ancillas.
"""

from math import erf

import numpy as np
import pennylane as qml

from .grid import grid_points


# ---------------------------------------------------------------- probabilities

def interval_masses(m, v, lo, delta, n):
    """Discretized Gaussian N(m, v) as the mass of each grid cell [s_i - delta/2, s_i + delta/2].

    This is the paper's convention (masses of intervals). The starter notebook's
    gaussian_probs evaluates the density at the grid points instead. Both are normalized
    over the grid, so the tails outside the grid are dropped.
    """
    s = grid_points(lo, delta, n)
    edges = np.append(s - delta / 2, s[-1] + delta / 2)
    cdf = np.array([0.5 * (1 + erf((e - m) / np.sqrt(2 * v))) for e in edges])
    p = np.diff(cdf)
    return p / p.sum()


# ---------------------------------------------------------------- angles

def gr_angles(p):
    """Grover-Rudolph angles, one array per level.

    Returns a list `thetas` with len(thetas) = n. thetas[l] has 2^l entries: entry b is the
    angle of the tree node whose prefix (the values of wires 0..l-1, wire 0 most significant)
    is the integer b. Angles are in the paper's convention, in [0, pi/2].
    """
    p = np.asarray(p, dtype=float)
    p = p / p.sum()
    n = int(np.log2(len(p)))
    if 2**n != len(p):
        raise ValueError("the number of probabilities must be a power of two")
    thetas = []
    for level in range(n):
        halves = p.reshape(2**level, 2, 2 ** (n - level - 1)).sum(axis=2)   # (nodes, left/right)
        node = halves.sum(axis=1)
        with np.errstate(invalid="ignore", divide="ignore"):
            ratio = np.where(node > 0, halves[:, 0] / node, 1.0)
        thetas.append(np.arccos(np.sqrt(np.clip(ratio, 0.0, 1.0))))
    return thetas


# ---------------------------------------------------------------- circuits

def _bits(b, length):
    """Integer b as a list of `length` bits, most significant first."""
    return [(b >> (length - 1 - j)) & 1 for j in range(length)]


def grover_rudolph(p, wires):
    """Grover-Rudolph circuit with one multi-controlled RY per tree node (2^n - 1 rotations).

    Call inside a QNode, in place of qml.StatePrep(np.sqrt(p), wires).
    """
    wires = list(wires)
    thetas = gr_angles(p)
    if len(thetas) != len(wires):
        raise ValueError("need log2(len(p)) wires")
    qml.RY(2 * thetas[0][0], wires=wires[0])
    for level in range(1, len(wires)):
        for b, theta in enumerate(thetas[level]):
            qml.ctrl(qml.RY(2 * theta, wires=wires[level]),
                     control=wires[:level], control_values=_bits(b, level))


def uniformly_controlled_ry(angles, controls, target, tol=0.0):
    """Uniformly controlled RY: applies RY(angles[b]) to `target` when the controls hold the integer b.

    Ancilla-free transpilation into RY and CNOT (Gray-code ladder). With k controls it uses
    2^k RY and 2^k CNOT gates. The RY angles come from a Walsh-Hadamard transform of `angles`:
    with Gray codes g_i = i ^ (i >> 1), the target ends up rotated by
    sum_i (-1)^{popcount(b & g_i)} phi_i, so phi = M^T angles / 2^k with M[b, i] = (-1)^{popcount(b & g_i)}.

    RY gates with |phi| <= tol are skipped (tol = 0 keeps all of them, as in the paper's count).
    """
    controls = list(controls)
    k = len(controls)
    angles = np.asarray(angles, dtype=float)
    if k == 0:
        if abs(angles[0]) > tol or tol == 0.0:
            qml.RY(angles[0], wires=target)
        return
    size = 2**k
    gray = [i ^ (i >> 1) for i in range(size)]
    sign = np.array([[(-1) ** bin(b & g).count("1") for g in gray] for b in range(size)])
    phi = sign.T @ angles / size
    for i in range(size):
        if abs(phi[i]) > tol or tol == 0.0:
            qml.RY(phi[i], wires=target)
        changed = gray[i] ^ gray[(i + 1) % size]          # exactly one bit changes
        bit = changed.bit_length() - 1                    # its position (0 = least significant)
        qml.CNOT(wires=[controls[k - 1 - bit], target])


ENCODINGS = ("stateprep", "grover_rudolph")


def prepare(p, wires, encoding="stateprep"):
    """Load a message into `wires`. The single entry point used by every node.

    encoding="stateprep"       qml.StatePrep(sqrt(p)): fast to simulate (default).
    encoding="grover_rudolph"  our Grover-Rudolph circuit in RY and CNOT (Gray code): explicit gates,
                               needed to count the real cost of a node or to add hardware noise.

    Both prepare exactly the same state (checked in notebooks/01_encoding.ipynb and tests/), so node
    results do not depend on this choice; only gate counts and simulation time do.
    """
    p = np.asarray(p, dtype=float)
    p = p / p.sum()
    if encoding == "stateprep":
        qml.StatePrep(np.sqrt(p), wires=list(wires))
    elif encoding == "grover_rudolph":
        grover_rudolph_gray(p, wires)
    else:
        raise ValueError(f"unknown encoding {encoding!r}; choose one of {ENCODINGS}")


def grover_rudolph_gray(p, wires, tol=0.0):
    """Grover-Rudolph circuit transpiled into RY and CNOT only (paper, Section 6).

    Uses 2^n - 1 RY and 2^n - 2 CNOT gates, no ancillas. With tol > 0, RY gates whose
    angle is below tol are skipped (for a symmetric distribution many angles vanish).
    """
    wires = list(wires)
    thetas = gr_angles(p)
    if len(thetas) != len(wires):
        raise ValueError("need log2(len(p)) wires")
    for level in range(len(wires)):
        uniformly_controlled_ry(2 * thetas[level], wires[:level], wires[level], tol=tol)
