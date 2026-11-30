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
| firing rate $r_i$ | measurement probability $p_i$ (amplitudes $\sqrt{p_i}$) |
| decoding to mean and variance | mean and variance of the measured distribution |
| addition node $z = x + y$ | quantum adder $\lvert x\rangle\lvert y\rangle\lvert 0\rangle \to \lvert x\rangle\lvert y\rangle\lvert x+y\rangle$ |
| scaling node $z = a\,y$ | relabelling of the grid |
| equality node $z = x = y$ | normalized product of the two messages, via a quantum circuit with post-selection |

Applications: one and several steps of the car-tracking Kalman filter from [1], shot analysis of
the read-out, and extensions (fully quantum chain of nodes, amplitude amplification).

## Repository structure

```
├── qbp/                    shared Python package
│   ├── grid.py             grids, discretized Gaussians, decoding, closed-form updates
│   ├── encoding.py         Grover-Rudolph state preparation
│   ├── nodes.py            addition, scaling and equality nodes
│   ├── amplification.py    amplitude amplification for the equality node
│   ├── noise.py            hardware noise on the equality node
│   ├── chain.py            fully quantum chain of nodes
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
│   ├── 03_kalman.ipynb     Kalman filter
│   ├── 04_shots.ipynb      shot analysis
│   └── 05_extensions.ipynb extensions and final figures
├── experiments/chain/      costs of the fully quantum chain (notebook 05, section 5)
├── experiments/noise/      scripts for the longer noise simulations (notebook 05, section 4.4)
├── tests/                  automatic checks (python -m pytest tests)
├── figures/                figures
├── results/                numerical results
├── report/                 report
├── pitch/                  presentation
└── references/             references
```

## Requirements

Python 3.10+, [PennyLane](https://pennylane.ai), NumPy, SciPy, Matplotlib (see `requirements.txt`).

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

Further references are listed in [`references/`](references/README.md).
