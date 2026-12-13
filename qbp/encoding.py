"""Grover-Rudolph state preparation (arXiv:2601.17930).

Wire 0 is the most significant bit. The paper's R(theta) is qml.RY(2 * theta).
"""

from math import erf

import numpy as np
import pennylane as qml

from .grid import grid_points


# probabilities

def interval_masses(m, v, lo, delta, n):
    """Gaussian N(m, v) as the mass of each grid cell (the paper's convention), normalized on the grid."""
    s = grid_points(lo, delta, n)
    edges = np.append(s - delta / 2, s[-1] + delta / 2)
    cdf = np.array([0.5 * (1 + erf((e - m) / np.sqrt(2 * v))) for e in edges])
    p = np.diff(cdf)
    return p / p.sum()


# angles

def gr_angles(p):
    """Grover-Rudolph angles: thetas[l][b] is the angle of the node at level l with prefix b."""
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


# circuits

def _bits(b, length):
    """Bits of b, most significant first."""
    return [(b >> (length - 1 - j)) & 1 for j in range(length)]


def grover_rudolph(p, wires):
    """Grover-Rudolph circuit with multi-controlled RY gates."""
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
    """RY(angles[b]) on `target` when the controls hold b, using 2^k RY and 2^k CNOT (Gray code).

    RY gates with angle below tol are skipped; tol=0 keeps all of them.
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
    """Load a message into `wires`, with qml.StatePrep or with our Grover-Rudolph circuit (same state)."""
    p = np.asarray(p, dtype=float)
    p = p / p.sum()
    if encoding == "stateprep":
        qml.StatePrep(np.sqrt(p), wires=list(wires))
    elif encoding == "grover_rudolph":
        grover_rudolph_gray(p, wires)
    else:
        raise ValueError(f"unknown encoding {encoding!r}; choose one of {ENCODINGS}")


def grover_rudolph_gray(p, wires, tol=0.0):
    """Grover-Rudolph circuit in RY and CNOT only: 2^n - 1 RY and 2^n - 2 CNOT."""
    wires = list(wires)
    thetas = gr_angles(p)
    if len(thetas) != len(wires):
        raise ValueError("need log2(len(p)) wires")
    for level in range(len(wires)):
        uniformly_controlled_ry(2 * thetas[level], wires[:level], wires[level], tol=tol)
