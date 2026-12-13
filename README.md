# Quantum Gaussian Belief Propagation

A quantum circuit implementation of Gaussian belief propagation, developed as the course project
for the Quantum AI course at Maastricht University (Tutorial III, Option B).

**Authors:** Angelica Arpino, Chiara Guercilena, Paola Pinna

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

## Results in short

| Question | Answer |
|---|---|
| Are the nodes correct? | Yes. They equal the exact discrete result to machine precision, and one Kalman step matches the closed form to $10^{-8}$ |
| How many shots are needed? | The error falls as $1/\sqrt{S}$. The equality node keeps only a fraction $p_{\text{succ}}$ of the shots: about 1 in 20 in a typical Kalman update |
| When is it expensive? | When the observation is surprising: at the outlier of our 10-step filter 1 shot in 2,300 is kept |
| Does amplitude amplification fix it? | In simulation yes: 31 times fewer circuit runs per kept shot at the outlier, but each run needs 116 times more CNOTs (with one work qubit) |
| Does the fix survive noise? | Only if used sparingly and with low error rates |
| Does it work on a real chip? | On `ibm_kingston` the normal update gives the right mean (variance 1.4–1.6 times too large); the outlier update is not usable |
| Is it better than a classical method? | No quantum advantage: with the same circuit runs, the closed form on estimated means and variances is always more accurate |

All the numbers, step by step: [`docs/results.md`](docs/results.md).

## Where to start

1. `notebooks/01`–`04`: the required tasks (encoding, scaling and equality nodes, Kalman step, shot analysis).
2. `notebooks/05`–`07`: the extensions (10-step filter, amplification, noise, fully quantum chain; Fisher information; IBM hardware).

## Design decisions

| Decision | Choice | Why |
|---|---|---|
| How to load a message | Grover-Rudolph, transpiled into `RY` and `CNOT` with a Gray code | It makes the encoding and its cost explicit; the naive multi-controlled version needs about 40 times more CNOTs with 6 qubits and 100 times more with 8 |
| Which encoding the nodes use | Option `encoding="stateprep"` (default) or `"grover_rudolph"`, through one function `prepare` | Same state (checked), so results do not change; `StatePrep` is faster to simulate, Grover-Rudolph gives real gate counts and is needed for hardware noise |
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
| Tests | Automatic tests in `tests/` | Every node and encoding is checked against an exact reference after each change |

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
├── docs/                   detailed results, step by step
├── figures/                figures of the notebooks
├── results/                saved numerical results and raw IBM counts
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
