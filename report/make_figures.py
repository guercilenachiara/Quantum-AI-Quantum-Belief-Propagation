"""Figures 2 and 3 of the report.

Fig. 2: p_succ of the equality node (circuit) against Delta * N(m_x - m_y; 0, v_x + v_y),
        same settings as notebooks/02_nodes.ipynb.
Fig. 3: shot analysis. The RMS errors are the saved outputs of notebooks/04_shots.ipynb
        (50 repetitions, seed 0); they are written to results/shots_rms.csv. No re-run.
"""
import os, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import norm

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)
from qbp import Grid, gaussian_probs
from qbp.nodes import equality_node

FIG = os.path.join(ROOT, "figures"); RES = os.path.join(ROOT, "results")
os.makedirs(FIG, exist_ok=True); os.makedirs(RES, exist_ok=True)
plt.rcParams.update({"font.size": 10})

# ---------------- Fig. 2 ----------------
fig, axes = plt.subplots(1, 2, figsize=(8, 2.9))
seps = np.linspace(0, 6, 25)
g = Grid(-8.0, 16.0 / 63, 6)
sim = [equality_node(gaussian_probs(0.0, 0.5, *g), gaussian_probs(d, 1.0, *g), g)[1] for d in seps]
xs = np.linspace(0, 6, 200)
axes[0].semilogy(seps, sim, "o", ms=4, label="circuit")
axes[0].semilogy(xs, g.delta * norm.pdf(xs, 0, np.sqrt(1.5)), "k-", lw=1,
                 label=r"$\Delta\,\mathcal{N}(m_x-m_y;0,v_x+v_y)$")
axes[0].set_xlabel(r"$|m_x - m_y|$   ($v_x = 0.5$, $v_y = 1$, $n = 6$)")
axes[0].set_ylabel(r"$p_{\mathrm{succ}}$"); axes[0].set_title("(a) disagreeing messages")
axes[0].legend(fontsize=8); axes[0].grid(alpha=0.3, which="both")
ns = np.arange(3, 10); sim_n, th_n = [], []
for n in ns:
    gn = Grid(-8.0, 16.0 / (2**n - 1), n)
    sim_n.append(equality_node(gaussian_probs(1.0, 0.5, *gn), gaussian_probs(2.0, 1.0, *gn), gn)[1])
    th_n.append(gn.delta * norm.pdf(1.0, 0, np.sqrt(1.5)))
axes[1].semilogy(ns, sim_n, "o", ms=4, label="circuit")
axes[1].semilogy(ns, th_n, "k-", lw=1, label=r"$\Delta\,\mathcal{N}(\cdot)$, $\Delta \propto 2^{-n}$")
axes[1].set_xlabel(r"qubits per register $n$ (range $[-8, 8]$)")
axes[1].set_title("(b) finer grids"); axes[1].legend(fontsize=8); axes[1].grid(alpha=0.3, which="both")
plt.tight_layout(); plt.savefig(os.path.join(FIG, "fig_psucc.pdf")); plt.close()
print("fig 2 max rel. dev. (a):", np.max(np.abs(np.array(sim) / (g.delta * norm.pdf(seps, 0, np.sqrt(1.5))) - 1)))

# ---------------- Fig. 3 ----------------
S = np.array([100, 1_000, 10_000, 100_000], float)
data = {  # notebooks/04_shots.ipynb, cell 8 (saved output)
    "addition": dict(v=0.8, p=1.0, m=[0.09527, 0.02879, 0.00899, 0.00269], var=[0.11150, 0.03732, 0.01030, 0.00371],
                     failed=[0, 0, 0, 0]),
    "equality": dict(v=1 / 3, p=0.03705, m=[0.31386, 0.09224, 0.02586, 0.01072], var=[0.23099, 0.08191, 0.02557, 0.00751],
                     failed=[0.18, 0, 0, 0]),
}
with open(os.path.join(RES, "shots_rms.csv"), "w") as f:
    f.write("node,shots,rms_mean,rms_var,fraction_runs_without_estimate,reps,seed\n")
    for name, d in data.items():
        for s, a, b, fl in zip(S, d["m"], d["var"], d["failed"]):
            f.write(f"{name},{int(s)},{a},{b},{fl},50,0\n")
fig, axes = plt.subplots(1, 2, figsize=(8, 2.9))
for (name, d), c in zip(data.items(), ["C0", "C1"]):
    axes[0].loglog(S, d["m"], "o-", color=c, label=f"{name} node")
    axes[0].loglog(S, np.sqrt(d["v"] / (d["p"] * S)), "--", color=c, lw=1)
axes[0].set_xlabel("total shots $S$"); axes[0].set_ylabel("RMS error of the mean")
axes[0].set_title(r"(a) mean; dashed: $\sqrt{v/(p_{\mathrm{succ}}S)}$"); axes[0].grid(alpha=0.3, which="both"); axes[0].legend(fontsize=8)
for (name, d), c in zip(data.items(), ["C0", "C1"]):
    axes[1].loglog(S, d["var"], "o-", color=c, label=f"{name} node")
    axes[1].loglog(S, d["v"] * np.sqrt(2 / (d["p"] * S)), "--", color=c, lw=1)
axes[1].set_xlabel("total shots $S$"); axes[1].set_ylabel("RMS error of the variance")
axes[1].set_title(r"(b) dashed: $v\sqrt{2/(p_{\mathrm{succ}}S)}$"); axes[1].grid(alpha=0.3, which="both"); axes[1].legend(fontsize=8)
plt.tight_layout(); plt.savefig(os.path.join(FIG, "fig_shots.pdf")); plt.close()
for name, d in data.items():
    print(name, "slopes", np.polyfit(np.log10(S), np.log10(d["m"]), 1)[0], np.polyfit(np.log10(S), np.log10(d["var"]), 1)[0])

# ---------------- Fig. (Kalman step) ----------------
from qbp.kalman import kalman_step, kalman_closed, M0, V0, MU_U, VAR_U, VAR_Y
from qbp.nodes import addition_node
from qbp import decode
y1 = 5.8
step = kalman_step(M0, V0, y1)
gk = step["grids"]
(m_post, v_post), = kalman_closed([y1])
m_pred, v_pred = M0 + MU_U, V0 + VAR_U
fig, axes = plt.subplots(1, 2, figsize=(8, 2.9))
ax = axes[0]
px0 = gaussian_probs(M0, V0, *gk["x"]); pu = gaussian_probs(MU_U, VAR_U, *gk["u"])
p_pred, g_pred = addition_node(px0, gk["x"], pu, gk["u"])
ax.plot(gk["x"].points, px0 / gk["x"].delta, color="C0", label=r"prior $x_0 \sim \mathcal{N}(1, 0.5)$")
ax.plot(gk["u"].points, pu / gk["u"].delta / 8, color="C4", label=r"force $u_1$ (density $/8$)")
ax.bar(g_pred.points, p_pred / g_pred.delta, width=g_pred.delta, alpha=0.45, color="C2", label="prediction (addition node)")
xs = np.linspace(-2, 8, 400)
ax.plot(xs, norm.pdf(xs, m_pred, np.sqrt(v_pred)), "k--", lw=1, label="closed form")
ax.set_xlim(-2, 8); ax.set_xlabel("position"); ax.set_ylabel("density"); ax.set_title("(a) predict: 19 qubits")
ax.legend(fontsize=7, loc="upper left")
ax = axes[1]; gu = gk["update"]
pp = gaussian_probs(*step["prediction"], *gu); pl = gaussian_probs(y1, VAR_Y, *gu)
pz, ps = equality_node(pp, pl, gu)
ax.plot(gu.points, pp / gu.delta, color="C2", label="prediction (re-encoded)")
ax.plot(gu.points, pl / gu.delta, color="C3", label=r"likelihood $\mathcal{N}(5.8, 2)$")
ax.bar(gu.points, pz / gu.delta, width=gu.delta, alpha=0.45, color="C1", label="posterior (equality node)")
xs = np.linspace(gu.points[0], gu.points[-1], 400)
ax.plot(xs, norm.pdf(xs, m_post, np.sqrt(v_post)), "k--", lw=1, label="closed form")
ax.set_xlim(0, 11); ax.set_xlabel("position"); ax.set_title(rf"(b) update: 12 qubits, $p_{{\mathrm{{succ}}}} = {ps:.3f}$")
ax.legend(fontsize=7, loc="upper right")
plt.tight_layout(); plt.savefig(os.path.join(FIG, "fig_kalman_step.pdf")); plt.close()
print("kalman step posterior", decode(pz, *gu), (m_post, v_post), "p_succ", ps)
