"""Number of Grover iterations k under noise: sweeps k instead of using the noiseless optimum k*.

* n = 3, outlier, every noise model of realistic.py, with and without the work qubit (exact);
  writes results/ext_noise_realistic_k.csv.
* n = 6, outlier and normal step of the filter, with the work qubit (Pauli trajectories, statistical error);
  writes results/ext_noise_n6_k.csv. About 15-20 minutes on 8 cores.
"""

from trajectories import *  # noqa: F401,F403  (numpy, qml, qbp names)
from trajectories import HERE, compile_simulator, run, statistics, write_gates
import realistic as rl

from qbp.grid import grid_around
from qbp.noise import noisy_probs

RESULTS = os.path.join(HERE, "..", "..", "results")


def sweep_n3():
    g = grid_around(0.5 * 14.7, 2.0, 3, 2.5)
    a, b = gaussian_probs(5.0, 0.51, *g), gaussian_probs(9.7, 2.0, *g)
    ideal = a * b / np.sum(a * b)
    rows = ["model,work_qubit,k,cnot,p_kept,mean_error,var_ratio,tv"]
    for work in (False, True):
        for k in (0, 1, 2, 3, 4, 5, 6, 8, 10, 13):
            ops, q = equality_gates(a, b, 3, k, work)
            routed, pos = rl.line(ops, q)
            runs = [(m, count_cnot(ops), rl.sim(ops, q, 3, **kw)) for m, kw in rl.MODELS]
            for p in (1e-3, 1e-4):
                J = noisy_probs(routed, q, p).reshape((2,) * q).transpose(pos).reshape(8, 8, -1).sum(2)
                runs.append((f"CNOT {'1e-3' if p == 1e-3 else '1e-4'}; line connectivity", count_cnot(routed), J))
            rows += [f'"{m}",{work},{k},{c},' + ",".join(f"{x:.6f}" for x in rl.stat(J, g, ideal)) for m, c, J in runs]
    with open(os.path.join(RESULTS, "ext_noise_realistic_k.csv"), "w") as f:
        f.write("\n".join(rows) + "\n")


def sweep_n6():
    ys = simulate_car(10, np.random.default_rng(1), outliers={6: 4.0})[1]
    closed = kalman_closed(ys)
    rows = ["case,p2,k,cnot,trajectories,p_kept,mean_error,mean_error_se,var_ratio,var_ratio_se,tv,tv_se,total_error_1e6_cnot"]
    grid = [("outlier", 6, 1e-3, (0, 1, 2, 3, 5, 8, 12, 37)), ("outlier", 6, 1e-4, (0, 2, 5, 10, 20, 37)),
            ("normal", 5, 1e-3, (0, 1, 2, 3)), ("normal", 5, 1e-4, (0, 1, 2, 3))]
    with tempfile.TemporaryDirectory() as tmp:
        exe = compile_simulator(tmp)
        for case, t, p2, ks in grid:
            m, v = closed[t - 2][0] + MU_U, closed[t - 2][1] + VAR_U
            g = update_grid(m, v, ys[t - 1], VAR_Y, 6)
            a, b = gaussian_probs(m, v, *g), gaussian_probs(ys[t - 1], VAR_Y, *g)
            ideal = a * b / np.sum(a * b)
            for k in ks:
                ops, q = equality_gates(a, b, 6, k, k > 0)
                c, path = count_cnot(ops), os.path.join(tmp, "gates")
                write_gates(ops, q, 6, path)
                T = 160000 if k == 0 else max(1600, int(9e6 / c))
                f, se = statistics(run(exe, path, p2, T, seed=7), g, ideal)
                err = np.sqrt(f[1] ** 2 + f[2] * decode(ideal, *g)[1] / (1e6 / c * f[0]))
                rows.append(f"{case},{p2:g},{k},{c},{T},{f[0]:.6f},{f[1]:.6f},{se[1]:.6f},{f[2]:.6f},{se[2]:.6f},"
                            f"{f[3]:.6f},{se[3]:.6f},{err:.6f}")
                print(rows[-1], flush=True)
    with open(os.path.join(RESULTS, "ext_noise_n6_k.csv"), "w") as f:
        f.write("\n".join(rows) + "\n")


if __name__ == "__main__":
    sweep_n3()
    sweep_n6()
