"""Ten filter steps with a noisy update node (n = 3, exact read-out). The prediction is the closed form,
so the noise of the addition node is NOT included. Writes results/ext_noise_multistep.csv.
"""

import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", ".."))
import numpy as np  # noqa: E402

from qbp.amplification import optimal_iterations  # noqa: E402
from qbp.grid import gaussian_probs, grid_around  # noqa: E402
from qbp.kalman import M0, MU_U, V0, VAR_U, VAR_Y, kalman_closed, simulate_car  # noqa: E402
from qbp.noise import noisy_equality_node  # noqa: E402

if __name__ == "__main__":
    ys = simulate_car(10, np.random.default_rng(1), outliers={6: 4.0})[1]
    closed = kalman_closed(ys)
    rows = ["p2,scheme,step,k,mean_error,var_ratio"]
    for p2 in (0.0, 1e-4, 1e-3):
        for scheme in ("plain", "amplified", "amplified+work"):
            m, v = M0, V0
            for t, y in enumerate(ys):
                mp, vp = m + MU_U, v + VAR_U
                g = grid_around(0.5 * (mp + y), max(vp, VAR_Y), 3, 2.5)
                a, b = gaussian_probs(mp, vp, *g), gaussian_probs(y, VAR_Y, *g)
                k = 0 if scheme == "plain" else optimal_iterations(np.sum(a * b))
                r = noisy_equality_node(a, b, g, p2, k, scheme == "amplified+work")
                m, v = r["mean"], r["var"]
                rows.append(f"{p2:g},{scheme},{t + 1},{k},{m - closed[t][0]:.6f},{v / closed[t][1]:.6f}")
    with open(os.path.join(HERE, "..", "..", "results", "ext_noise_multistep.csv"), "w") as f:
        f.write("\n".join(rows) + "\n")
    print("\n".join(rows))
