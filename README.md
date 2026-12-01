# Quantum Gaussian Belief Propagation

A quantum circuit implementation of Gaussian belief propagation, developed as the course project
for the Quantum AI course (Tutorial III, Option B).

The project translates the spiking neural network model of Adamiat, Kouw and de Vries [1] into
quantum circuits: Gaussian messages are encoded in qubit registers, the factor graph nodes
(addition, scaling, equality) are implemented as quantum operations, and the means and variances
are read back from measurements. All results are validated against the closed-form Gaussian
message updates and the closed-form Kalman filter.

## Model

| Paper (spiking network) | Quantum version |
|---|---|
| neurons at grid points $s_i$ | basis states $\lvert i\rangle$ of an $n$-qubit register ($2^n$ grid points) |
| firing rate $r_i$ | measurement probability $p_i$ (amplitudes $\sqrt{p_i}$), loaded with Grover-Rudolph |
| decoding to mean and variance | mean and variance of the measured distribution |
| addition node $z = x + y$ | QFT adder $\lvert x\rangle\lvert y\rangle\lvert 0\rangle \to \lvert x\rangle\lvert y\rangle\lvert x+y\rangle$: the output is the convolution of the messages |
| scaling node $z = a\,y$ | relabelling of the grid, no gates ($X$ on every qubit to reverse the register when $a < 0$) |
| equality node $z = x = y$ | CNOT between the registers and post-selection on $i = j$: the output is the normalized product of the messages |

## What has been done

### Step 1: guided demos (`demos/`)

The three PennyLane demos of the assignment, worked through with examples from this project.

* **Quantum arithmetic:** an adder acting on two registers in superposition outputs the **convolution** of
  the two distributions, which is the addition node. The output needs one extra qubit to avoid wrap-around.
* **Arithmetic with the QFT:** adders built by hand from the QFT and checked against PennyLane. Our adder
  costs $O(n^2)$ gates, while the default decomposition of `qml.OutAdder` grows like $n\,2^n$.
* **Amplitude amplification:** on a Gaussian register, the probability of a rare event rises from 0.023 to
  0.992 with 5 iterations, and the distribution **inside** the event is unchanged. Cost per useful sample
  drops from $1/p$ to about $\pi/(2\sqrt p)$ circuit applications ($\pi/(4\sqrt p)$ iterations, two applications
  each). Fixed-point amplification handles an unknown $p$.

Reading notes on the Grover-Rudolph paper [5], suggested by the instructor, are in
[`references/grover_rudolph_notes.md`](references/grover_rudolph_notes.md).

### Step 2: the quantum belief propagation model (`notebooks/01`–`03`)

* **Encoding (`01_encoding`).** Messages are loaded with the Grover-Rudolph algorithm instead of the
  black-box `qml.StatePrep`. Checked against the paper's worked example and against `StatePrep` (amplitudes
  equal to about $2 \cdot 10^{-13}$). Cost: $2^n - 1$ `RY` and $2^n - 2$ `CNOT` gates, linear in the grid size and
  exponential in the number of qubits. `StatePrep` turns out to be the same construction. Loading the messages
  is the dominant cost of the equality node (124 of 130 CNOTs with 6 qubits per register); in the addition node of the
  filter the adder costs more (258 CNOTs against 140 for the two loads).
* **Scaling node (`02_nodes`).** $z = a\,y$ keeps the probabilities and changes only the grid
  ($\text{lo} \to a\,\text{lo}$, $\Delta \to a\Delta$): no gates. Exact for $a = -1.5, -0.2, 0.5, 2$.
* **Equality node (`02_nodes`).** Load both messages, apply a CNOT from each qubit of $x$ to the matching qubit
  of $y$ (the $y$ register then holds $i \oplus j$), measure $y$ and keep the shots where it reads 0
  ($i = j$). Kept shots follow $p_x p_y / \sum p_x p_y$. Matches `equality_closed` exactly and with 100,000
  real circuit shots. Cost: $2n$ qubits, two loads and $n$ CNOT gates; a fraction
  $p_{\text{succ}} = \sum_i p_x(i)p_y(i) \approx \Delta\,\mathcal N(m_x - m_y;\, 0,\, v_x + v_y)$ of the
  shots is usable (0.037 in the starter's example).
* **One Kalman step (`03_kalman`).** Predict with the addition node (19 qubits), decode and re-encode,
  update with the equality node (12 qubits). The posterior matches the closed-form Kalman filter to about
  $10^{-8}$. $p_{\text{succ}}$ of the update is the **evidence** of the observation times the grid spacing
  $\Delta$: a surprising observation is more expensive to process, and a finer grid too.

### Step 3: shot analysis (`notebooks/04_shots`)

100 to 100,000 shots, 50 repetitions, RMS error against the closed form.

* The error of the decoded mean and variance scales as $1/\sqrt{S}$ for both nodes (fitted slopes
  $-0.50$ to $-0.52$), following $\sqrt{v/S}$ and $v\sqrt{2/S}$ with no free parameter.
* The equality node needs about **27 times more runs** for the same number of useful samples ($1/p_{\text{succ}}$)
  and about **11 times more** for the same error of the mean (its posterior is narrower). Against kept shots
  the two nodes behave the same.
* The discretization error of the grids is far below the sampling error: sampling is the only relevant error.
* Simulated shots (multinomial) were checked against sampling the actual circuits.

### Extensions (`notebooks/05_extensions`, `06_fisher`, `07_ibm_hardware`)

There are six extensions. The first three answer one question: the equality node wastes most of its shots, can amplitude
amplification fix this, and does the fix survive hardware noise? The others ask how much information the read-out
extracts (4), what happens on a real processor (5), and whether the nodes can be chained without decoding (6).

**1. Kalman filter over 10 steps, with an outlier.** The car is simulated for 10 steps; at step 6 the sensor
reads 4 units too far.

* With exact read-out the quantum posterior equals the closed-form filter at every step (errors below
  $10^{-6}$): errors do not build up along the chain.
* At normal steps $p_{\text{succ}}$ is 2–6%; at the outlier it drops to about $4 \cdot 10^{-4}$ (1 shot in 2,300).
* With finite shots the outlier sets the budget of the whole filter: with 1,000 shots per node every run stops
  at step 6 (fewer than 2 kept shots), with 10,000 about one run in eight. When the run goes on, the error
  jumps at the outlier and stays high for the following steps.

**2. Amplitude amplification of the equality node** (`qbp/amplification.py`). Grover iterations with
the oracle "the $y$ register reads 0"; the number of iterations $k^*$ is computed from
$p_{\text{succ}} = \sum_i p_x(i)p_y(i)$, which is known when the messages are loaded.

* The kept fraction follows $\sin^2((2k+1)\theta)$ exactly: from 3.7% to 97% with $k^* = 4$. The output message
  is unchanged (differences around $10^{-15}$).
* Work per kept shot (applications of the node circuit $U$): from $1/p_{\text{succ}}$ to about
  $\pi/(2\sqrt{p_{\text{succ}}})$, 2.5 to 4.4 times less at normal steps and **31 times less at the outlier**.
* In the filter no run fails any more, even with 1,000 shots per node, and the outlier no longer
  dominates the error: at step 6 the RMS error of the mean is 0.019 with 10,000 amplified shots per node (0.31 with 10,000
  plain shots).
* **The price is circuit depth:** with 6 qubits per register a run goes from 130 CNOTs to about 7,200
  ($k^* = 4$) and about 65,000 at the outlier ($k^* = 37$). One extra work qubit makes the run about
  4 times shorter (1,746 and 15,078 CNOTs).
* **In CNOTs per kept shot** the gain is smaller than in applications of $U$: at a normal step (step 5) 2,272 for plain
  post-selection, 5,501 with amplification and 1,362 with amplification and a work qubit; at the outlier 302,231, 65,413
  and 15,082.

**3. Hardware noise** (`qbp/noise.py`, `experiments/noise/`). A density-matrix simulator with a two-qubit
depolarizing channel after every CNOT (checked against PennyLane's `default.mixed`), on an update with
3 qubits per register. Read-out errors, correlated bursts, ZZ crosstalk, decoherence and linear connectivity
are tested as well, and 6 qubits per register with random Pauli trajectories.

* **Post-selecting a rare event also selects errors:** at the outlier even the short plain circuit fails
  (variance 4.3 times too large at $10^{-3}$ error per CNOT).
* Amplification can reduce this damage, best if used **sparingly** (fewer iterations than $k^*$) and with a work qubit;
  with $k^*$ iterations it can be worse than plain post-selection.
* At a fixed budget of $10^6$ CNOTs (3 qubits per register, $k^*$ iterations, a work qubit, all-to-all connectivity, CNOT
  errors only) it beats plain post-selection at the outlier up to $2$–$3 \cdot 10^{-3}$ error per CNOT, where all the
  errors are already large. At normal steps plain post-selection is better.
* With 6 qubits per register: at $10^{-4}$ per CNOT amplification clearly helps at the outlier; at $10^{-3}$ no
  circuit we tried gives a usable posterior.
* Limitations: one node at a time, choices of noise parameters are ours, the best $k$ is chosen with the
  noiseless answer (it shows what is possible, not a procedure), no error mitigation. A real device is used in
  extension 5.

**4. Fisher information of the read-out** (`qbp/fisher.py`, `notebooks/06_fisher`). The estimation tools of
Lecture 11 (classical and quantum Fisher information, Cramér-Rao bound) applied to the nodes. The capacity tools
(Fisher matrix, effective dimension, generalisation bounds) do not apply, because nothing is trained.

* **The read-out is optimal.** Messages have real amplitudes $\sqrt{p_i}$, so the computational-basis measurement
  reaches the quantum Fisher information ($F_C = F_Q$): no measurement extracts more per shot. A phase encoding would
  give $F_C = 0$ in the same basis.
* **The decoding is efficient.** The shot errors of the equality node of Step 3 reach the Cramér-Rao bound within the
  statistical scatter.
* **Grid resolution.** A spacing up to one standard deviation keeps all the information; our Kalman grids use
  0.16–0.35.
* **Post-selection throws the information away.** A run of the equality node keeps 0.4–3% of the Fisher information
  about the observation that a run read on both registers carries, and more than half of it is in the number of kept
  shots, not in their positions.
* **Fair comparison.** With the same number of circuit runs, processing all shots classically (product of the two
  histograms) is about 2 times more accurate than amplification at normal steps. At the outlier, **on our update
  grid**, amplification wins against this shape-free classical method (RMS 0.013 against 0.020 with 100,000 runs).
  This is not a general advantage: it depends on the grid, and the count ignores that amplified runs are much deeper.
  The Gaussian plug-in (closed form on the estimated means and variances) is the best in every case. Reading both
  registers destroys the posterior state, so the quantum node makes sense only when its output must stay quantum
  (extension 6), and even there the chain alone gives no quantum advantage.
* **With noise, information is not accuracy:** the Fisher information of the noisy outlier node rises while its mean is
  off by 0.26; Fisher information does not see bias.

**5. Real IBM hardware** (`qbp/hardware.py`, `experiments/ibm/`, `notebooks/07_ibm_hardware`). The equality node of
extension 3 (3 qubits per register, normal observation and outlier, plain and amplified) compiled for **ibm_kingston**
(Heron r2, 156 qubits), first on its calibrated noise model (`FakeKingston`), then on the real processor: three jobs,
about 2 minutes of QPU time on the free plan. Read-out errors are corrected with calibration circuits run in the same job.
TV is the total variation distance from the noiseless posterior on the same grid (0 = equal, 1 = disjoint).

* **On the chip the circuits become 2 to 3 times longer:** 15 logical CNOTs become 30-45 CZ gates after routing, and 87
  ($k = 1$) become 187-200 (valid runs); $k^* = 13$ would need about 2,100.
* **Normal step: the node works on the device.** After read-out mitigation the posterior mean is within about 0.06 of
  the exact one (variance 1.4-1.6 times too large, TV 0.04-0.06, on good qubits). In the paired run (same data qubits,
  same job) plain and amplified circuits are equally accurate (TV 0.058), and per application of the node circuit
  amplification keeps no more shots (0.17 against 0.21).
* **Outlier: no circuit we tried gives a usable posterior.** In the paired run the TV is 0.49 (plain) and 0.46
  (amplified, $k = 1$) and the variance is 7-9 times too large. Amplification gains nothing usable: the TV is a little
  smaller, but the mean is further off (6.68 against 6.06, exact 5.95).
* **Why it differs from the noise model.** For the logical circuits (15 and 87 CNOTs) the depolarizing model with the
  device's median CZ error predicts TV 0.29 and 0.20, so it is too optimistic. It leaves out routing (2.3 to 3 CZ per
  logical CNOT here), read-out errors, relaxation, crosstalk and qubits worse than the median. These are the likely
  causes, but we did not separate them. The $2$–$3\cdot 10^{-3}$ threshold of extension 3 is not tested by these runs:
  it is per logical CNOT, with $k^* = 13$ and a fixed CNOT budget.
* **One faulty qubit can dominate:** qubit 107 read 0 instead of 1 in 27-29% of the shots during our jobs, while the
  calibration published minutes before gave 1.3%. At the normal step the circuits placed on it had a TV about 4 times
  larger (0.21 against 0.05). Measuring the read-out of the qubits actually used exposed it. In the second job our
  script chose a bad work qubit (121) by its index; those two circuits are discarded and the third job repeats them
  with the work qubit chosen by its CZ error.

**6. Fully quantum chain** (`qbp/chain.py`, `experiments/chain/`, `notebooks/05_extensions` section 5). The update acts
directly on the adder's output register, without decoding in between.

* The output register is entangled with the inputs (about 5 bits), yet the kept shots give the exact posterior: terms
  with different inputs do not interfere. For the same reason the chain alone gives no quantum advantage; what coherence
  adds is the possibility of amplification.
* Two updates: the equality node with the likelihood in a register, or one **ancilla** rotated by the known likelihood
  (quantum rejection sampling), which keeps about 16 times more runs.
* With an in-place adder and qubits measured, reset and reused, the filter runs **10 steps on 12 qubits** (the hybrid
  filter needs 19), with errors below $10^{-6}$ (the map of each step is computed exactly from the circuit); but a run
  must survive every step: 14% of the runs are left after 5 steps and $4 \cdot 10^{-4}$ after 10. Resetting $u$ leaves
  a mixed state, so the whole 12-qubit chain cannot be amplified.
* **Without noise the ancilla is the cheaper update:** at the outlier a kept shot costs 18,556 CNOTs against 302,231 for
  the register, and 2,826 if the ancilla is amplified ($k = 9$, one work qubit).
* **At equal CNOT budget** the chain beats the hybrid filter (with the same ancilla update, not amplified) before the
  outlier (after 5 steps 0.023 against 0.052, $2.6 \cdot 10^6$ CNOTs) and loses after it (after 10 steps 0.081 against
  0.046, $5.2 \cdot 10^7$ CNOTs).
* **With noise the ancilla is more fragile at the outlier:** at $10^{-4}$ per CNOT the TV is 0.152 against 0.042 for
  the register without amplification, and 0.040 against 0.005 with the best $k$ tried (both with a work qubit). At
  $10^{-3}$ neither is usable. **Efficiency and robustness pull in opposite directions.**
* Limitations: the ancilla needs the likelihood as a known function, so it does not replace the equality node between
  two unknown messages; the register version of the chain step is run on a reduced grid (23 qubits; the full one needs
  27); noise is studied on one update, not on the whole chain.

### Still to do

* Report and pitch.

## Design decisions

| Decision | Choice | Why |
|---|---|---|
| How to load a message | Grover-Rudolph, transpiled into `RY` and `CNOT` with a Gray code | It makes the encoding and its cost explicit (report questions on encoding and cost); the naive multi-controlled version needs about 40 times more CNOTs with 6 qubits and 100 times more with 8 |
| Which encoding the nodes use | Option `encoding="stateprep"` (default) or `"grover_rudolph"`, through one function `prepare` | Same state (checked), so results do not change; `StatePrep` is faster to simulate, Grover-Rudolph gives real gate counts and is needed for hardware noise. One entry point keeps the code flexible |
| Discretized Gaussian | Density evaluated at the grid points, as in the starter | On our grids it decodes closest to the closed-form variance; interval masses add about $\Delta^2/12$ |
| Adder in the addition node | Our QFT adder (`adder="qft"`, default); `qml.OutAdder` still available | Same unitary (checked), $O(n^2)$ gates instead of about $n\,2^n$, about 10 times faster to simulate |
| Scaling with $a < 0$ | $X$ on every qubit (default) or a negative spacing | Both exact; the first keeps every grid with a positive spacing |
| Equality node | CNOT comparison and post-selection | It works for any two messages, with $n$ CNOT and no ancilla. A single-ancilla comparator gives the same $p_{\text{succ}}$ with a multi-controlled gate and an extra qubit |
| Update in the fully quantum chain | Ancilla rotated by the likelihood (the register version is kept for comparison) | The likelihood is a known function: 1 qubit instead of $n$ and about 16 times more runs kept; more fragile with noise |
| Grids in the Kalman step | Predict: spacing set by the narrower message (1.5 points per standard deviation of $u$), $\pm 5$ standard deviations; update: common grid, 6 qubits | The adder needs equal spacing; 5 qubits would already give errors of $10^{-8}$ in one normal step, more qubits only lower $p_{\text{succ}}$. The cost of the outlier depends on this choice |
| Shots in the analysis | Multinomial / binomial simulation | Equivalent to sampling the circuits (checked), much faster |
| Number of Grover iterations | $k^*$ from $p_{\text{succ}}$, computed classically from the two messages | Both messages are known when they are loaded; fixed-point amplification is not needed. $k^*$ is the noiseless optimum: with noise fewer iterations are better |
| Simulating the amplified node | `encoding="matrix"`: each load as a precomputed unitary | Same state as Grover-Rudolph (checked), much faster when a run loads the messages tens of times |
| Noise simulation | Own density-matrix simulator, CNOT errors first, other noise models as checks | No sampling error, so the noise bias is seen directly; checked against `default.mixed` |
| Hardware runs | Jobs submitted only by `experiments/ibm/run_real.py --submit` (dry run by default); counts, layouts and device calibration saved in `results/`; the API key stays in the user folder | QPU time is limited and real jobs cannot be undone; the notebook only analyses saved results, so it can be re-run by anyone without an account |
| Safety net | Automatic tests in `tests/` | Every node and encoding is checked against an exact reference after each change |

## Repository structure

```
├── qbp/                    shared Python package
│   ├── grid.py             grids, discretized Gaussians, decoding, closed-form updates
│   ├── encoding.py         Grover-Rudolph state preparation, prepare()
│   ├── nodes.py            addition, scaling and equality nodes
│   ├── amplification.py    amplitude amplification for the equality node
│   ├── noise.py            hardware noise on the equality node
│   ├── chain.py            fully quantum chain of nodes
│   ├── fisher.py           Fisher information, Cramér-Rao, estimators of the posterior mean
│   ├── hardware.py         the equality node on IBM hardware (Qiskit), read-out mitigation
│   ├── kalman.py           closed-form, hybrid and fully quantum Kalman filters
│   └── shots.py            finite-shot sampling and error analysis
├── demos/                  step 1: guided PennyLane demos
│   ├── 01_quantum_arithmetic.ipynb       quantum arithmetic operators
│   ├── 02_qft_arithmetic.ipynb           arithmetic with the QFT
│   └── 03_amplitude_amplification.ipynb  amplitude amplification
├── notebooks/
│   ├── 00_starter.ipynb    original starter notebook
│   ├── 01_encoding.ipynb   Grover-Rudolph encoding of a message
│   ├── 02_nodes.ipynb      scaling and equality nodes
│   ├── 03_kalman.ipynb     one step of the Kalman filter
│   ├── 04_shots.ipynb      shot analysis
│   ├── 05_extensions.ipynb extensions and final figures
│   ├── 06_fisher.ipynb     Fisher information of the read-out
│   └── 07_ibm_hardware.ipynb  the equality node on ibm_kingston
├── experiments/chain/      costs of the fully quantum chain (notebook 05, section 5)
├── experiments/noise/      scripts for the longer noise simulations (notebook 05, section 4.4)
├── experiments/ibm/        save the IBM account; submit the hardware jobs (notebook 07)
├── tests/                  automatic checks (python -m pytest tests)
├── figures/                figures
├── results/                numerical results
├── report/                 report
├── pitch/                  presentation
└── references/             references and reading notes
```

## Requirements

Python 3.11+, [PennyLane](https://pennylane.ai) (tested with 0.45.1), NumPy, SciPy, Matplotlib, Jupyter, pytest; Qiskit and
Qiskit Aer, and `qiskit-ibm-runtime` for `notebooks/07` and `experiments/ibm/`:

    pip install -r requirements.txt
    python -m pytest tests

The tests and the notebooks need no IBM account; only `experiments/ibm/` does. `experiments/noise/` also needs a C compiler
to rerun the trajectories; the notebooks read the saved results.

## References

1. S. Adamiat, W. M. Kouw, B. de Vries, *A Spiking Neural Network Implementation of Gaussian
   Belief Propagation*, [arXiv:2512.10638](https://arxiv.org/abs/2512.10638) (2025).
2. G. H. Low, T. J. Yoder, I. L. Chuang, *Quantum inference on Bayesian networks*,
   Phys. Rev. A **89**, 062315 (2014), [arXiv:1402.7359](https://arxiv.org/abs/1402.7359).
3. M. Ozols, M. Roetteler, J. Roland, *Quantum rejection sampling*,
   [arXiv:1103.2774](https://arxiv.org/abs/1103.2774).
4. N. Wiebe, C. Granade, *Can small quantum systems learn?*,
   [arXiv:1512.03145](https://arxiv.org/abs/1512.03145).
5. A. Falcó, D. Falcó-Pomares, H. G. Matthies, *A Rigorous and Self-Contained Proof of the Grover-Rudolph
   State Preparation Algorithm*, [arXiv:2601.17930](https://arxiv.org/abs/2601.17930) (2026).
6. S. L. Braunstein, C. M. Caves, *Statistical distance and the geometry of quantum states*,
   Phys. Rev. Lett. **72**, 3439 (1994).
7. J. J. Meyer, *Fisher information in noisy intermediate-scale quantum applications*, Quantum **5**, 539 (2021).

Further references are listed in [`references/`](references/README.md).
