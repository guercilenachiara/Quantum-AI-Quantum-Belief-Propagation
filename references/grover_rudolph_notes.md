# Reading notes: the Grover-Rudolph state preparation algorithm

A. Falcó, D. Falcó-Pomares, H. G. Matthies, *A Rigorous and Self-Contained Proof of the Grover-Rudolph State
Preparation Algorithm*, [arXiv:2601.17930](https://arxiv.org/abs/2601.17930) (v2, May 2026).
Suggested by the course instructor.

## Why it matters for us

The starter notebook loads every message with `qml.StatePrep(np.sqrt(p))`, which hides how a Gaussian is
actually loaded into qubits and what it costs. This paper gives a construction, a correctness proof and error
bounds for exactly that step. It answers the report questions on **encoding** and on **quantum cost**.

## The construction (Sections 2-3)

* Target: a density $\varrho$ on $[0, 1]$, cut into $N = 2^n$ dyadic intervals $I_k = [k/2^n, (k+1)/2^n]$ with
  masses $p_k = \int_{I_k}\varrho$. Goal: $U\lvert 0\rangle^{\otimes n} = \sum_k \sqrt{p_k}\,\lvert k\rangle$.
* Binary tree: each interval splits into a left and a right half, $p_w = p_{0w} + p_{1w}$.
* One angle per tree node: $\cos^2\theta_w = p_{0w}/p_w$, $\sin^2\theta_w = p_{1w}/p_w$ (and $\theta_w = 0$
  if $p_w = 0$). The first angle splits $[0, 1/2]$ from $[1/2, 1]$.
* Circuit: stage $\ell$ applies one rotation to the next qubit for each of the $2^{\ell-1}$ patterns of the
  qubits already prepared (a *uniformly controlled* $R_y$). Total: $N - 1 = 2^n - 1$ controlled rotations,
  no ancillas, no post-selection (Theorem 2.4).
* Convention: the paper's $R(\theta)$ is a real rotation with $R(\theta)\lvert 0\rangle = \cos\theta\lvert 0\rangle + \sin\theta\lvert 1\rangle$,
  so in PennyLane $R(\theta) =$ `qml.RY(2 * theta)` (Remark 4.3).
* Bit order: the paper writes $k = z_1 2^0 + \dots + z_n 2^{n-1}$ and the first stage acts on $z_n$, the most
  significant bit. In PennyLane the most significant bit is wire 0.
* Worked example (Section 5.1): a triangle density with $n = 3$ gives $\theta = \pi/4$,
  $\theta_0 = \pi/3$, $\theta_1 = \pi/6$, ... Useful as a unit test for our implementation.

## Error results (Sections 4-5)

* **Angle errors (Theorem 4.1).** If every angle is off by at most $\eta$, the output distribution moves by at
  most $\min(1, n\eta)$ in total variation distance. The error grows with the depth $n$ of the tree, not with
  the $2^n - 1$ gates. With physical $R_y$ angles off by $\delta$: $\min(1, n\delta/2)$.
* **Shot noise (Remark 5.1, Table 2).** Estimating the **whole** distribution from $S$ shots has a TV error of
  order $\sqrt{2^n/S}$, so the shots needed grow like $2^n$.
* **Design rule (Corollary 5.2).** $b \ge \log_2(2n\pi/\varepsilon)$ bits of angle precision and
  $S \ge 2^{n+1}\log(2/\delta)/\varepsilon^2$ shots give $\mathrm{TV} \le \varepsilon$ with confidence
  $1 - \delta$.
* Numerics (Qiskit Aer, $n \le 4$, simulator only): 8-bit angles are already below the shot noise for
  $S \le 4096$.

## Critical remarks

* The paper proves correctness and error bounds; it **claims no quantum advantage**. The gate count
  $2^n - 1$ is exponential in the number of qubits, i.e. linear in the number of grid points.
* The angles are computed **classically** from the masses $p_w$, which needs the whole distribution.
  For a Gaussian the masses come from the CDF (error function), so this is cheap, but it means a new circuit
  must be compiled for every message.
* Remark 5.1 derives $\mathrm{TV} \le \sqrt{2^n\log(2/\delta)/(2S)}$ from Hoeffding plus a union bound on each
  coordinate. That argument, done literally, gives a bound growing like $2^n$, not $\sqrt{2^n}$. The
  $\sqrt{2^n/S}$ scaling is still right on average: by Cauchy-Schwarz,
  $\mathbb E[\mathrm{TV}] \le \tfrac12\sqrt{2^n/S}$. Worth a footnote if we quote the bound.
* The starter notebook evaluates the Gaussian density **at the grid points** and normalizes; Grover-Rudolph
  uses the **mass of each interval**. For fine grids the difference is small, but we should state which one
  we use.

## What we will use (phase 2a of our plan)

1. Implement Grover-Rudolph in PennyLane (uniformly controlled `qml.RY`) for our Gaussian messages and check it
   against `qml.StatePrep` and against the paper's $n = 3$ example.
2. Report the cost of loading a message: $2^n - 1$ controlled rotations, and the elementary gate count after
   decomposition, for each node (the equality node loads two messages).
3. Contrast with our read-out: the decoded **mean** has a statistical error of about $\sigma/\sqrt S$,
   independent of $n$, while learning the whole distribution needs about $2^n/\varepsilon^2$ shots.
4. If we do the hardware-noise extension: Theorem 4.1 predicts how angle errors move the output, a bound we
   can test.
