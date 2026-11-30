"""Extension: the equality node on IBM hardware (Qiskit).

The node is the same circuit as in qbp.noise: Grover-Rudolph loads, CNOT comparison, optionally k Grover
iterations with one work qubit, all written in CNOT and one-qubit gates (qbp.noise.equality_gates). Here it
is converted to a Qiskit circuit, compiled for an IBM processor (its native gates and qubit connectivity),
and run either on a "fake" backend (a local simulator with the noise model calibrated on that processor)
or on the real processor through Qiskit Runtime.

Bit order. PennyLane wire 0 is the most significant bit of a register; Qiskit prints bitstrings with the
last classical bit first. Data wire w is measured into classical bit w, so the printed string is reversed
before reading the registers.
"""

import numpy as np
import pennylane as qml
from qiskit import QuantumCircuit, transpile
from qiskit.circuit.library import UnitaryGate

from .grid import Grid, decode, gaussian_probs, grid_around
from .noise import equality_gates

# The setting of notebook 05, section 4: prediction N(5, 0.51), likelihood N(y, 2), 3 qubits per register.
M_PRED, V_PRED, V_Y = 5.0, 0.51, 2.0
CASES = {"normal": 5.8, "outlier": 9.7}


def noise_case(y, n=3, m_pred=M_PRED, v_pred=V_PRED, v_y=V_Y):
    """Grid and the two messages of one update (same grid as notebook 05, section 4)."""
    g = grid_around(0.5 * (m_pred + y), v_y, n, width=2.5)
    return g, gaussian_probs(m_pred, v_pred, *g), gaussian_probs(y, v_y, *g)


def to_qiskit(ops, qubits, n_measured):
    """Qiskit circuit from a list of PennyLane CNOT / one-qubit operations; wires 0..n_measured-1 measured."""
    qc = QuantumCircuit(qubits, n_measured)
    for op in ops:
        if op.name == "CNOT":
            qc.cx(*[int(w) for w in op.wires])
        else:
            qc.append(UnitaryGate(qml.matrix(op)), [int(op.wires[0])])
    qc.measure(range(n_measured), range(n_measured))
    return qc


def equality_qiskit(px, py, n, k=0, work_qubit=False):
    """The equality node (k Grover iterations) as a Qiskit circuit measuring the 2n data qubits."""
    ops, qubits = equality_gates(np.asarray(px) / np.sum(px), np.asarray(py) / np.sum(py), n, k, work_qubit)
    return to_qiskit(ops, qubits, 2 * n)


def compile_for(qc, backend, seed=7, optimization_level=3, initial_layout=None):
    """Compile for `backend`; returns the circuit and its size (two-qubit gates, depth, physical qubits).
    `initial_layout` (physical qubits for wires 0, 1, ...) forces where the circuit starts."""
    tqc = transpile(qc, backend=backend, optimization_level=optimization_level, seed_transpiler=seed,
                    initial_layout=initial_layout)
    ops = tqc.count_ops()
    two_q = sum(c for name, c in ops.items() if name in ("cz", "ecr", "cx", "swap"))
    layout = tqc.layout.final_index_layout() if tqc.layout is not None else list(range(qc.num_qubits))
    return tqc, {"two_qubit": int(two_q), "depth": int(tqc.depth()), "layout": list(layout)}


def counts_to_joint(counts, n):
    """Counts {bitstring: count} -> array joint[i, j] (x register = i, y register = j), wire 0 = MSB."""
    joint = np.zeros((2**n, 2**n))
    for key, c in counts.items():
        bits = key.replace(" ", "")[::-1]          # bits[w] = classical bit w = data wire w
        i, j = int(bits[:n], 2), int(bits[n:2 * n], 2)
        joint[i, j] += c
    return joint


def analyse(counts, grid: Grid, px, py, readout=None):
    """Kept fraction, decoded posterior and distance from the noiseless posterior on the same grid.

    `counts` is a Qiskit counts dict (or a joint array from counts_to_joint). With `readout` (the
    per-qubit error rates from readout_errors) the read-out errors are inverted first (mitigation); the
    kept fraction and the posterior are then estimates, not counts.
    """
    n = grid.n
    joint = counts_to_joint(counts, n) if isinstance(counts, dict) else np.asarray(counts, dtype=float)
    shots = joint.sum()
    if readout is not None:
        joint = mitigate_readout(joint / shots, readout) * shots
    kept = joint[:, 0]
    n_kept = kept.sum()
    ideal = np.asarray(px) * np.asarray(py)
    ideal = ideal / ideal.sum()
    out = {"shots": int(round(shots)), "kept_shots": float(n_kept), "p_kept": float(n_kept / shots)}
    if n_kept < 2:
        return {**out, "pz": None, "mean": np.nan, "var": np.nan, "tv": np.nan}
    pz = kept / n_kept
    mean, var = decode(pz, *grid)
    return {**out, "pz": pz, "mean": float(mean), "var": float(var), "tv": float(0.5 * np.abs(pz - ideal).sum())}


# ---------------------------------------------------------------- read-out error mitigation

def measured_qubits(tqc, n_measured):
    """Physical qubits on which the compiled circuit measures its data wires 0..n_measured-1."""
    phys = {}
    for inst in tqc.data:
        if inst.operation.name == "measure":
            phys[tqc.find_bit(inst.clbits[0]).index] = tqc.find_bit(inst.qubits[0]).index
    return [phys[w] for w in range(n_measured)]


def readout_calibration(phys, backend):
    """Two calibration circuits on the physical qubits `phys`: all prepared in 0, and all in 1 (X),
    measured into classical bits 0..len(phys)-1."""
    circuits = []
    for flip in (False, True):
        qc = QuantumCircuit(backend.num_qubits, len(phys))
        if flip:
            qc.x(phys)
        qc.measure(phys, range(len(phys)))
        circuits.append(transpile(qc, backend=backend, initial_layout=list(range(backend.num_qubits)),
                                  optimization_level=0))
    return circuits


def readout_errors(counts0, counts1, n_bits):
    """Read-out error rates (P(1 | 0), P(0 | 1)) of each classical bit 0..n_bits-1 from the calibration counts."""
    def frac_one(counts, b):
        tot = sum(counts.values())
        return sum(c for k, c in counts.items() if k.replace(" ", "")[::-1][b] == "1") / tot
    return [(frac_one(counts0, b), 1.0 - frac_one(counts1, b)) for b in range(n_bits)]


# ---------------------------------------------------------------- the experiment

# (case, Grover iterations k, work qubit). k* = 1 at the normal step and 13 at the outlier; a run with
# k* = 13 would need about 2,000 CZ gates, so at the outlier we try a few iterations (notebook 05: with
# noise fewer iterations than k* are better).
EXPERIMENT = [("normal", 0, False), ("normal", 1, True),
              ("outlier", 0, False), ("outlier", 1, True), ("outlier", 2, True), ("outlier", 4, True)]


def build_experiment(backend, n=3, plan=EXPERIMENT, seed=7):
    """Compile every circuit of `plan` for `backend`, plus two read-out calibration circuits on all the
    physical qubits they measure. An entry (case, k, work, layout) forces the physical qubits of the run.
    Returns (list of dicts with the circuits and their sizes, calibration circuits, list of the
    calibrated physical qubits)."""
    runs = []
    for case, k, work, *layout in plan:
        layout = layout[0] if layout else None
        g, px, py = noise_case(CASES[case], n)
        tqc, info = compile_for(equality_qiskit(px, py, n, k, work), backend, seed=seed, initial_layout=layout)
        runs.append({"case": case, "k": k, "work": work, "circuit": tqc, "forced_layout": layout,
                     "measured": measured_qubits(tqc, 2 * n), **info})
    phys = sorted({q for r in runs for q in r["measured"]})
    return runs, readout_calibration(phys, backend), phys


def sampling_tv(px, py, n_kept, rng, reps=500):
    """Total variation distance that `n_kept` perfect (noiseless) kept shots would show by chance alone:
    mean and standard deviation over `reps` draws. A measured distance near this value is not noise."""
    ideal = np.asarray(px) * np.asarray(py)
    ideal = ideal / ideal.sum()
    n_kept = max(int(round(n_kept)), 1)
    tv = [0.5 * np.abs(rng.multinomial(n_kept, ideal) / n_kept - ideal).sum() for _ in range(reps)]
    return float(np.mean(tv)), float(np.std(tv))


def rates_for(run, phys, rates):
    """Read-out error rates of the data wires of one run, from the calibration of all qubits `phys`."""
    return [rates[phys.index(q)] for q in run["measured"]]


def mitigate_readout(joint, rates):
    """Invert independent per-qubit read-out errors on a joint distribution over the data wires.

    joint[i, j] with wire 0 the most significant bit of i. Each wire w is measured through the matrix
    A_w = [[1 - p10, p01], [p10, 1 - p01]] (columns: true value); we apply A_w^{-1} on its axis, clip the
    small negative values this can produce and renormalize.
    """
    q = len(rates)
    t = np.asarray(joint, dtype=float).reshape((2,) * q)
    for w, (p10, p01) in enumerate(rates):
        inv = np.linalg.inv(np.array([[1 - p10, p01], [p10, 1 - p01]]))
        t = np.moveaxis(np.tensordot(inv, t, axes=(1, w)), 0, w)
    t = np.clip(t, 0, None)
    return (t / t.sum()).reshape(np.shape(joint))


def two_qubit_error(backend, gate=None):
    """Median two-qubit gate error and read-out error reported by the backend's calibration."""
    t = backend.target
    gate = gate or next(g for g in ("cz", "ecr", "cx") if g in t.operation_names)
    e2 = [p.error for p in t[gate].values() if p is not None and p.error is not None]
    ro = [p.error for p in t["measure"].values() if p is not None and p.error is not None]
    return float(np.median(e2)), float(np.median(ro))


def run_sampler(circuits, backend, shots, seed=None):
    """Run compiled circuits with the Qiskit Runtime Sampler; returns (list of counts, job).

    On a fake backend this runs locally (no account, no QPU time). On a real backend it submits a job
    that uses QPU time from the account.
    """
    from qiskit_ibm_runtime import SamplerV2

    sampler = SamplerV2(mode=backend)
    if seed is not None:
        sampler.options.simulator.seed_simulator = seed
    if np.ndim(shots) == 0:
        shots = [shots] * len(circuits)
    job = sampler.run([(c, None, int(s)) for c, s in zip(circuits, shots)])
    result = job.result()
    return [r.data.c.get_counts() for r in result], job
