"""Fully quantum chain: the update acts on the adder's output without decoding.

The update is either the equality node ("register") or one ancilla rotated by the known likelihood
("ancilla", quantum rejection sampling).
"""

import numpy as np
import pennylane as qml

from .encoding import prepare, uniformly_controlled_ry
from .grid import Grid, gaussian_probs
from .nodes import qft_out_adder

METHODS = ("ancilla", "register")


def likelihood_rotation(lik, wires, ancilla):
    """Rotate the ancilla so that it reads 1 with probability L(z) / Lmax."""
    lik = np.asarray(lik, dtype=float)
    uniformly_controlled_ry(2 * np.arcsin(np.sqrt(np.clip(lik / lik.max(), 0, 1))), list(wires), ancilla)


def ancilla_equality_circuit(px, lik, n, encoding="stateprep"):
    """Equality node with the likelihood in an ancilla: wires 0..n-1 (x) and n (ancilla, kept if 1)."""
    prepare(px, list(range(n)), encoding)
    likelihood_rotation(lik, range(n), n)


def ancilla_equality_node(px, lik, grid: Grid, encoding="stateprep"):
    """Equality node when the second message is a known function. Returns (pz, p_succ)."""
    n = grid.n

    @qml.qnode(qml.device("default.qubit", wires=n + 1))
    def circuit():
        ancilla_equality_circuit(px, lik, n, encoding)
        return qml.probs(wires=range(n + 1))

    kept = circuit().reshape(2**n, 2)[:, 1]
    return kept / kept.sum(), float(kept.sum())


def chain_step_circuit(px, pu, lik, nx, nu, method="ancilla", encoding="stateprep"):
    """Adder and update. Returns the wires (x, u, out, flag)."""
    n_out = max(nx, nu) + 1
    xw, uw = list(range(nx)), list(range(nx, nx + nu))
    ow = list(range(nx + nu, nx + nu + n_out))
    flag = [ow[-1] + 1] if method == "ancilla" else list(range(ow[-1] + 1, ow[-1] + 1 + n_out))
    prepare(px, xw, encoding)
    prepare(pu, uw, encoding)
    qft_out_adder(xw, uw, ow)
    if method == "ancilla":
        likelihood_rotation(lik, ow, flag[0])
    else:
        prepare(lik, flag, encoding)
        for a, b in zip(ow, flag):
            qml.CNOT(wires=[a, b])
    return xw, uw, ow, flag


def chain_step(px, gx: Grid, pu, gu: Grid, m_lik, v_lik, method="ancilla", encoding="stateprep"):
    """One filter step without decoding, with likelihood N(m_lik, v_lik).

    entropy is the entanglement (bits) between the output register and the inputs before the update.
    """
    if method not in METHODS:
        raise ValueError(f"unknown method {method!r}; choose one of {METHODS}")
    if not np.isclose(gx.delta, gu.delta):
        raise ValueError("chain_step needs the same grid spacing for x and u")
    gz = Grid(gx.lo + gu.lo, gx.delta, max(gx.n, gu.n) + 1)
    lik = gaussian_probs(m_lik, v_lik, *gz)
    qubits = gx.n + gu.n + gz.n + (1 if method == "ancilla" else gz.n)

    @qml.qnode(qml.device("default.qubit", wires=qubits))
    def circuit():
        _, _, ow, flag = chain_step_circuit(px, pu, lik, gx.n, gu.n, method, encoding)
        return qml.probs(wires=ow + flag)

    joint = circuit().reshape(2**gz.n, -1)
    kept = joint[:, 1 if method == "ancilla" else 0]
    # |psi> = sum_z |phi_z>|z> with orthogonal |phi_z>: the output register is diagonal and its entropy is
    # the Shannon entropy of p(z)
    pz = joint.sum(axis=1)
    entropy = float(-np.sum(pz[pz > 1e-300] * np.log2(pz[pz > 1e-300])))
    return {"pz": kept / kept.sum(), "grid": gz, "p_succ": float(kept.sum()), "qubits": qubits, "entropy": entropy}


def in_place_adder(x_wires, u_wires):
    """|x>|u> -> |x + u mod 2^n>|u>."""
    qml.QFT(wires=x_wires)
    nu = len(u_wires)
    for j, xw in enumerate(x_wires):
        for i, uw in enumerate(u_wires):
            angle = 2 * np.pi * 2 ** (nu - 1 - i) / 2 ** (j + 1)
            if not np.isclose(angle % (2 * np.pi), 0):
                qml.ControlledPhaseShift(angle, wires=[uw, xw])
    qml.adjoint(qml.QFT)(wires=x_wires)


class Window:
    """Moving grid of the x register: recentred at every step by changing the labels only."""

    def __init__(self, grid: Grid):
        self.base, self.delta, self.n, self.offset = grid.lo, grid.delta, grid.n, 0

    def advance(self, gu: Grid):
        c = (2**gu.n) // 2
        self.base += gu.lo + c * self.delta
        self.offset = (self.offset + c) % 2**self.n

    @property
    def points(self):
        return self.base + ((np.arange(2**self.n) - self.offset) % 2**self.n) * self.delta


def step_kraus(pu, lik, nx, nu):
    """Kraus operators of one step, one per value of u (u and the ancilla are reset afterwards)."""
    xw, uw, anc = list(range(nx)), list(range(nx, nx + nu)), nx + nu

    @qml.qnode(qml.device("default.qubit", wires=nx + nu + 1))
    def circuit(basis):
        qml.StatePrep(basis, wires=xw)
        prepare(pu, uw, "grover_rudolph")
        in_place_adder(xw, uw)
        likelihood_rotation(lik, xw, anc)
        return qml.state()

    out = circuit(np.eye(2**nx)).reshape(2**nx, 2**nx, 2**nu, 2)    # (input, x, u, ancilla)
    return np.transpose(out[:, :, :, 1], (2, 1, 0))                 # (u, x out, x in)
