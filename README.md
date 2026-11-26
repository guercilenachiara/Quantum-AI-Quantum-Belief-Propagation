# Quantum-AI-Quantum-Belief-Propagation

Course project for the **Quantum AI course, Tutorial III, Option B**: a quantum circuit
version of the Gaussian belief propagation model in
S. Adamiat, W. M. Kouw and B. de Vries, *A Spiking Neural Network Implementation of Gaussian
Belief Propagation*, [arXiv:2512.10638](https://arxiv.org/abs/2512.10638).

## The idea

| Paper (spiking network) | This project (quantum circuit) |
|---|---|
| neurons at grid points $s_i$ | basis states $\lvert i\rangle$ of an $n$-qubit register ($2^n$ grid points) |
| firing rate $r_i$ | measurement probability $p_i$ (amplitudes $\sqrt{p_i}$) |
| decoding to mean and variance | mean and variance of the measured distribution |
| addition node | quantum adder $\lvert x\rangle\lvert y\rangle\lvert 0\rangle \to \lvert x\rangle\lvert y\rangle\lvert x+y\rangle$ |
| scaling node | our derivation (notebook `01_nodes`) |
| equality node | our circuit design (notebook `01_nodes`) |

Every result is checked against the closed-form Gaussian message updates and the
closed-form Kalman filter.

## Repository layout

```
├── qbp/                    shared Python package: notebooks import from here
│   ├── grid.py             grids, discretized Gaussians, decode, closed-form rules
│   ├── nodes.py            addition, scaling and equality nodes
│   ├── amplification.py    amplitude amplification for the equality node
│   ├── kalman.py           closed-form, hybrid and fully quantum Kalman filters
│   └── shots.py            finite-shot sampling and RMS error analysis
├── notebooks/
│   ├── 00_starter.ipynb    original starter notebook (do not edit)
│   ├── 01_nodes.ipynb      scaling and equality nodes, amplitude amplification
│   ├── 02_kalman.ipynb     one step, several steps, fully quantum chain
│   ├── 03_shots.ipynb      shot analysis
│   └── 04_extensions.ipynb comparisons and final figures
├── figures/                figures for the report and the pitch
├── results/                saved numerical results
├── report/                 written report
├── pitch/                  slides for the 10-15 minute pitch
└── references/             papers and demos we cite
```

## Plan and roles

| Who | Core tasks | Extension |
|---|---|---|
| Person A | Scaling node, equality node (`qbp/nodes.py`) | Amplitude amplification (`qbp/amplification.py`) |
| Person B | One Kalman step (`qbp/kalman.py`) | Several time steps, fully quantum chain |
| Person C | Shot analysis (`qbp/shots.py`) | Success probability vs number of steps, hardware noise (optional) |

Main question of the project: **what does a quantum belief propagation offer, and what does
it cost** in qubits, circuit depth, shots and success probability?

## Getting started

```bash
git clone https://github.com/guercilenachiara/Quantum-AI-Quantum-Belief-Propagation.git
cd Quantum-AI-Quantum-Belief-Propagation
python -m venv .venv
# Windows: .venv\Scripts\activate    macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
jupyter notebook notebooks/
```

On Google Colab, use the commented lines in the first code cell of each notebook.

## Working together

- Put reusable code in `qbp/`, not in notebooks, so everyone uses the same version of each node.
- Work on your own branch (`git checkout -b nodes`, `kalman`, `shots`) and open a pull request to `main`.
- Clear notebook outputs before committing large plots; save final figures to `figures/`.
- Pull before you start working: `git pull origin main`.

## Deadlines

- **Pitch**: last lecture of the course (10-15 minutes plus questions, with peer grading).
- **Report**: last day of the exam week.
