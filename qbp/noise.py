"""Equality node with CNOT noise (density matrix).

Every CNOT is followed by a two-qubit depolarizing channel with error probability p2.
One-qubit gates and read-out are perfect.
"""

import numpy as np
import pennylane as qml

from .grid import Grid, decode
from .nodes import equality_circuit

GATE_SET = {"RX", "RY", "RZ", "PhaseShift", "Hadamard", "PauliX", "PauliY", "PauliZ", "S", "T", "SX",
            "Adjoint(S)", "Adjoint(T)", "CNOT", "GlobalPhase"}


def _reflection(wires, work):
    """I - 2|0...0><0...0|, with zero or one work wires."""
    if not work:
        qml.FlipSign([0] * len(wires), wires=wires)
        return
    for w in wires:
        qml.PauliX(w)
    qml.Hadamard(wires[-1])
    qml.MultiControlledX(wires=wires, work_wires=work, work_wire_type="zeroed")
    qml.Hadamard(wires[-1])
    for w in wires:
        qml.PauliX(w)


def equality_gates(px, py, n, k=0, work_qubit=False):
    """Gates (CNOT and one-qubit) of the node with k Grover iterations, and the number of qubits."""
    xw, yw = list(range(n)), list(range(n, 2 * n))
    work = [2 * n] if work_qubit else []

    def circuit():
        equality_circuit(px, py, n, "grover_rudolph")
        for _ in range(k):
            _reflection(yw, work)
            qml.adjoint(equality_circuit)(px, py, n, "grover_rudolph")
            _reflection(xw + yw, work)
            equality_circuit(px, py, n, "grover_rudolph")

    tape = qml.tape.make_qscript(circuit)()
    (tape,), _ = qml.transforms.decompose(tape, gate_set=GATE_SET)
    ops = [op for op in tape.operations if op.name != "GlobalPhase"]
    bad = {op.name for op in ops if len(op.wires) > 1 and op.name != "CNOT"}
    if bad:
        raise RuntimeError(f"gates not decomposed: {bad}")
    return ops, 2 * n + len(work)


def count_cnot(ops):
    return sum(op.name == "CNOT" for op in ops)


def _one_qubit(rho, u, w, q):
    for axis, m in ((w, u), (q + w, u.conj())):
        rho = np.moveaxis(np.tensordot(m, rho, axes=(1, axis)), 0, axis)
    return rho


def _cnot(rho, c, t, q):
    rho = rho.copy()
    for a, b in ((c, t), (q + c, q + t)):
        idx = [slice(None)] * (2 * q)
        idx[a] = 1
        sub = rho[tuple(idx)]
        rho[tuple(idx)] = np.flip(sub, axis=b - (b > a)).copy()
    return rho


def _depolarize(rho, a, b, p2, q):
    """Two-qubit depolarizing channel on qubits a and b."""
    lam = 16 * p2 / 15
    axes = (a, b, q + a, q + b)
    front = np.moveaxis(rho, axes, (0, 1, 2, 3))
    reduced = front[0, 0, 0, 0] + front[0, 1, 0, 1] + front[1, 0, 1, 0] + front[1, 1, 1, 1]
    out = (1 - lam) * front
    for i in (0, 1):
        for j in (0, 1):
            out[i, j, i, j] += lam / 4 * reduced
    return np.moveaxis(out, (0, 1, 2, 3), axes)


def noisy_probs(ops, qubits, p2):
    """Outcome probabilities of all qubits, starting from |0...0>."""
    rho = np.zeros((2,) * (2 * qubits), dtype=complex)
    rho[(0,) * (2 * qubits)] = 1.0
    pending = {}                                             # product of one-qubit gates per wire
    for op in ops:
        if op.name == "CNOT":
            c, t = op.wires
            for w in (c, t):
                if w in pending:
                    rho = _one_qubit(rho, pending.pop(w), w, qubits)
            rho = _cnot(rho, c, t, qubits)
            if p2 > 0:
                rho = _depolarize(rho, c, t, p2, qubits)
        else:
            w = op.wires[0]
            pending[w] = qml.matrix(op) @ pending.get(w, np.eye(2))
    for w, u in pending.items():
        rho = _one_qubit(rho, u, w, qubits)
    return np.real(np.diagonal(rho.reshape(2**qubits, 2**qubits))).copy()


def noisy_equality_node(px, py, grid: Grid, p2, k=0, work_qubit=False):
    """Equality node with k Grover iterations and CNOT error p2.

    tv is the total variation distance from the noiseless posterior on the same grid.
    """
    if not 0 <= p2 <= 15 / 16:
        raise ValueError("p2 must be between 0 and 15/16")
    px, py = np.asarray(px, float) / np.sum(px), np.asarray(py, float) / np.sum(py)
    n = grid.n
    ops, qubits = equality_gates(px, py, n, k, work_qubit)
    joint = noisy_probs(ops, qubits, p2).reshape(2**n, 2**n, -1).sum(axis=2)
    p_kept = joint[:, 0].sum()
    pz = joint[:, 0] / p_kept
    mean, var = decode(pz, *grid)
    ideal = px * py / np.sum(px * py)
    return {"pz": pz, "p_kept": float(p_kept), "mean": float(mean), "var": float(var),
            "cnot": count_cnot(ops), "tv": float(0.5 * np.abs(pz - ideal).sum())}
