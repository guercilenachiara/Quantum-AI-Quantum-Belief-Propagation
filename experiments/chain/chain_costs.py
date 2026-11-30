"""Costs of the fully quantum chain and of the ancilla update (notebooks/05, section 5). Writes three CSV
files in results/: ext_chain_costs.csv (CNOTs per kept shot of one update), ext_chain_noise.csv (ancilla
update with CNOT noise, several k) and ext_chain_budget.csv (error of the mean at equal CNOT budget).

Finite-shot runs of the hybrid filter use the closed expressions of the node outputs (convolution and
product), equal to the circuits' probabilities; the success probability of the update is the ancilla's.
"""

import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", ".."))
import numpy as np  # noqa: E402
import pennylane as qml  # noqa: E402

import qbp.kalman as K  # noqa: E402
from qbp.amplification import amplified_success, optimal_iterations  # noqa: E402
from qbp.chain import ancilla_equality_circuit, in_place_adder, likelihood_rotation  # noqa: E402
from qbp.encoding import prepare  # noqa: E402
from qbp.grid import Grid, decode, gaussian_probs  # noqa: E402
from qbp.kalman import (FilterFailure, MU_U, VAR_U, VAR_Y, centered_grid, kalman_closed,  # noqa: E402
                        kalman_fully_quantum, kalman_hybrid, simulate_car, update_grid)
from qbp.noise import GATE_SET, _reflection, count_cnot, equality_gates, noisy_probs  # noqa: E402
from qbp.nodes import qft_out_adder  # noqa: E402

RESULTS = os.path.join(HERE, "..", "..", "results")
YS = simulate_car(10, np.random.default_rng(1), outliers={6: 4.0})[1]
CLOSED = np.array(kalman_closed(YS))


def gates(circuit):
    tape = qml.tape.make_qscript(circuit)()
    (tape,), _ = qml.transforms.decompose(tape, gate_set=GATE_SET)
    ops = [o for o in tape.operations if o.name != "GlobalPhase"]
    assert all(len(o.wires) == 1 or o.name == "CNOT" for o in ops)
    return ops


def ancilla_gates(a, lik, k):
    """Ancilla update with k Grover iterations (n + 1 qubits, plus one work qubit when k > 0)."""
    n = int(np.log2(len(a)))

    def u():
        ancilla_equality_circuit(a, lik, n, "grover_rudolph")

    def circuit():
        u()
        for _ in range(k):
            qml.PauliZ(n)
            qml.adjoint(u)()
            _reflection(list(range(n + 1)), [n + 1])
            u()

    return gates(circuit), n + 1 + (k > 0)


def update_case(t):
    m, v, y = CLOSED[t - 2][0] + MU_U, CLOSED[t - 2][1] + VAR_U, YS[t - 1]
    g = update_grid(m, v, y, VAR_Y, 6)
    a, lik = gaussian_probs(m, v, *g), np.exp(-((g.points - y) ** 2) / (2 * VAR_Y))
    return g, a, lik, a * lik / np.sum(a * lik)


def save(name, rows):
    with open(os.path.join(RESULTS, name), "w") as f:
        f.write("\n".join(rows) + "\n")
    print("\n".join(rows), flush=True)


def costs():
    rows = ["step,update,p_succ,k,cnot_per_run,p_kept,cnot_per_kept_shot"]
    for t in (5, 6):
        g, a, lik, _ = update_case(t)
        b = lik / lik.sum()
        pr, pa = np.sum(a * b), np.sum(a * lik) / lik.max()
        kr, ka = optimal_iterations(pr), optimal_iterations(pa)
        for label, p, k, c in (("register", pr, 0, count_cnot(equality_gates(a, b, 6, 0)[0])),
                               ("register + amplification", pr, kr, count_cnot(equality_gates(a, b, 6, kr)[0])),
                               ("register + amplification + work qubit", pr, kr, count_cnot(equality_gates(a, b, 6, kr, True)[0])),
                               ("ancilla", pa, 0, count_cnot(ancilla_gates(a, lik, 0)[0])),
                               ("ancilla + amplification + work qubit", pa, ka, count_cnot(ancilla_gates(a, lik, ka)[0]))):
            kept = amplified_success(p, k)
            rows.append(f"{t},{label},{p:.6f},{k},{c},{kept:.6f},{c / kept:.1f}")
    save("ext_chain_costs.csv", rows)


def noise():
    rows = ["step,p2,k,cnot,p_kept,mean_error,var_ratio,tv"]
    for t, ks in ((5, (0,)), (6, (0, 1, 2, 3, 4, 6, 9))):
        g, a, lik, ideal = update_case(t)
        i = decode(ideal, *g)
        for p2 in (1e-5, 1e-4, 1e-3):
            for k in ks:
                ops, q = ancilla_gates(a, lik, k)
                kept = noisy_probs(ops, q, p2).reshape(64, 2, -1).sum(2)[:, 1]
                z = kept / kept.sum()
                d = decode(z, *g)
                rows.append(f"{t},{p2:g},{k},{count_cnot(ops)},{kept.sum():.6f},{d[0] - i[0]:.6f},{d[1] / i[1]:.6f},"
                            f"{0.5 * np.abs(z - ideal).sum():.6f}")
    save("ext_chain_noise.csv", rows)


def budget():
    gu = centered_grid(MU_U, VAR_U, np.sqrt(VAR_U) / 1.5)
    gx = Grid(1 - 0.5 * gu.delta * 127, gu.delta, 7)
    px, pu = gaussian_probs(1, 0.5, *gx), gaussian_probs(MU_U, VAR_U, *gu)
    xw, uw = list(range(7)), list(range(7, 7 + gu.n))
    c_prep = count_cnot(gates(lambda: prepare(px, xw, "grover_rudolph")))
    lik = np.exp(-((gx.points - 1) ** 2) / 4)
    c_step = count_cnot(gates(lambda: (prepare(pu, uw, "grover_rudolph"), in_place_adder(xw, uw),
                                       likelihood_rotation(lik, xw, 7 + gu.n))))
    ow = list(range(7 + gu.n, 7 + gu.n + 8))
    c_pred = count_cnot(gates(lambda: (prepare(px, xw, "grover_rudolph"), prepare(pu, uw, "grover_rudolph"),
                                       qft_out_adder(xw, uw, ow))))
    g, a, l6, _ = update_case(5)
    c_upd = count_cnot(ancilla_gates(a, l6, 0)[0])
    p = np.array(kalman_fully_quantum(YS)["p_step"])

    def add(px_, gx_, pu_, gu_, encoding=None):
        c = np.convolve(px_, pu_)
        n = max(gx_.n, gu_.n) + 1
        return np.r_[c, np.zeros(2**n - len(c))], Grid(gx_.lo + gu_.lo, gx_.delta, n)

    def equality(px_, pl_, g_, encoding=None):
        q = px_ * pl_
        return q / q.sum(), q.sum() / pl_.max()

    real = K.addition_node, K.equality_node
    K.addition_node, K.equality_node = add, equality
    rows = ["steps,shots_hybrid,cnot_budget,hybrid_failed,hybrid_runs,hybrid_rms,chain_p_total,chain_cnot_per_kept,"
            "chain_kept,chain_rms"]
    try:
        for T in (5, 6, 10):
            reach, total = np.r_[1, np.cumprod(p[:T])[:-1]], np.prod(p[:T])
            per_kept = (c_prep + c_step * reach.sum()) / total      # a run stops at the first rejected step
            for shots in (1000, 10000, 100000):
                means, failed = [], 0
                for r in range(200):
                    try:
                        means.append(kalman_hybrid(YS[:T], shots=shots, rng=np.random.default_rng(1000 + r))[-1]["posterior"][0])
                    except FilterFailure:
                        failed += 1
                B = shots * T * (c_pred + c_upd)
                rms = np.sqrt(np.mean((np.array(means) - CLOSED[T - 1, 0]) ** 2))
                rows.append(f"{T},{shots},{B:.0f},{failed},200,{rms:.6f},{total:.6g},{per_kept:.1f},{B / per_kept:.1f},"
                            f"{np.sqrt(CLOSED[T - 1, 1] / (B / per_kept)):.6f}")
    finally:
        K.addition_node, K.equality_node = real
    print("CNOTs: chain prep", c_prep, "chain step", c_step, "hybrid prediction", c_pred, "ancilla update", c_upd)
    save("ext_chain_budget.csv", rows)


if __name__ == "__main__":
    costs()
    noise()
    budget()
