"""Noisy equality node with n = 6 qubits per register, by Pauli trajectories (trajectories.c, compiled
on the fly with cc). Two updates of the 10-step filter of notebooks/05: step 5 (normal), step 6 (outlier).
Takes about 20 minutes on 8 cores; writes results/ext_noise_n6.csv. Same seeds, same numbers.
"""

import os
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", ".."))
import numpy as np  # noqa: E402
import pennylane as qml  # noqa: E402

from qbp.amplification import optimal_iterations  # noqa: E402
from qbp.grid import decode, gaussian_probs  # noqa: E402
from qbp.kalman import MU_U, VAR_U, VAR_Y, kalman_closed, simulate_car, update_grid  # noqa: E402
from qbp.noise import count_cnot, equality_gates  # noqa: E402

WORKERS = 8                    # part of the seeding: keep it to reproduce the numbers


def compile_simulator(folder):
    exe = os.path.join(folder, "t")
    subprocess.run(["cc", "-O3", "-ffast-math", "-o", exe, os.path.join(HERE, "trajectories.c")], check=True)
    return exe


def write_gates(ops, q, n, path):
    lines, pending = [], {}

    def flush(w):
        if w in pending:
            m = pending.pop(w)
            lines.append(f"0 {w} 0 " + " ".join("%.17g %.17g" % (x.real, x.imag) for x in m.ravel()))

    for o in ops:
        if o.name == "CNOT":
            for w in o.wires:
                flush(w)
            lines.append("1 %d %d" % tuple(o.wires))
        else:
            w = o.wires[0]
            pending[w] = np.asarray(qml.matrix(o), complex) @ pending.get(w, np.eye(2, dtype=complex))
    for w in list(pending):
        flush(w)
    with open(path, "w") as f:
        f.write(f"{q} {n} {len(lines)}\n" + "\n".join(lines) + "\n")


def run(exe, path, p2, trajectories, seed=1):
    """Batches (rows) of the unnormalized probabilities of register x on the kept shots."""
    T = max(trajectories, WORKERS * 10)

    def job(i):
        out = subprocess.run([exe, path, str(p2), str(T // WORKERS), str(seed * 1000 + i)],
                             capture_output=True, text=True, check=True).stdout
        return np.loadtxt(out.splitlines())

    with ThreadPoolExecutor(WORKERS) as ex:
        return np.vstack(list(ex.map(job, range(WORKERS))))


def statistics(batches, g, ideal):
    """(p_kept, mean error, variance ratio, tv) and their jackknife standard errors."""
    i = decode(ideal, *g)

    def f(m):
        d = decode(m / m.sum(), *g)
        return np.array([m.sum(), d[0] - i[0], d[1] / i[1], 0.5 * np.abs(m / m.sum() - ideal).sum()])

    J = len(batches)
    leave = np.array([f(np.delete(batches, j, 0).mean(0)) for j in range(J)])
    return f(batches.mean(0)), np.sqrt((J - 1) / J * ((leave - leave.mean(0)) ** 2).sum(0))


if __name__ == "__main__":
    ys = simulate_car(10, np.random.default_rng(1), outliers={6: 4.0})[1]
    closed = kalman_closed(ys)
    rows = ["case,p2,scheme,k,cnot,trajectories,p_kept,mean_error,mean_error_se,var_ratio,var_ratio_se,"
            "tv,tv_se,total_error_1e6_cnot,total_error_1e8_cnot"]
    with tempfile.TemporaryDirectory() as tmp:
        exe = compile_simulator(tmp)
        for case, t in (("normal", 5), ("outlier", 6)):
            m, v = closed[t - 2][0] + MU_U, closed[t - 2][1] + VAR_U
            g = update_grid(m, v, ys[t - 1], VAR_Y, 6)
            a, b = gaussian_probs(m, v, *g), gaussian_probs(ys[t - 1], VAR_Y, *g)
            ideal = a * b / np.sum(a * b)
            k = optimal_iterations(np.sum(a * b))
            for scheme, kk, w, T in (("plain", 0, False, 160000), ("amplified+work", k, True, 6400 if k < 10 else 1600),
                                     ("amplified", k, False, 3200 if k < 10 else 480)):
                ops, q = equality_gates(a, b, 6, kk, w)
                path = os.path.join(tmp, "gates")
                write_gates(ops, q, 6, path)
                for p2 in (1e-5, 1e-4, 1e-3):
                    f, se = statistics(run(exe, path, p2, T), g, ideal)
                    var = f[2] * decode(ideal, *g)[1]
                    err = [np.sqrt(f[1] ** 2 + var / (B / count_cnot(ops) * f[0])) for B in (1e6, 1e8)]
                    rows.append(f"{case},{p2:g},{scheme},{kk},{count_cnot(ops)},{T},{f[0]:.6f},{f[1]:.6f},{se[1]:.6f},"
                                f"{f[2]:.6f},{se[2]:.6f},{f[3]:.6f},{se[3]:.6f},{err[0]:.6f},{err[1]:.6f}")
                    print(rows[-1], flush=True)
    with open(os.path.join(HERE, "..", "..", "results", "ext_noise_n6.csv"), "w") as f:
        f.write("\n".join(rows) + "\n")
