# References

## Starting point
- S. Adamiat, W. M. Kouw, B. de Vries, *A Spiking Neural Network Implementation of Gaussian Belief Propagation*, [arXiv:2512.10638](https://arxiv.org/abs/2512.10638) (2025).

## Quantum inference and rejection sampling (equality node, amplitude amplification)
- G. H. Low, T. J. Yoder, I. L. Chuang, *Quantum inference on Bayesian networks*, Phys. Rev. A 89, 062315 (2014), [arXiv:1402.7359](https://arxiv.org/abs/1402.7359).
- M. Ozols, M. Roetteler, J. Roland, *Quantum rejection sampling*, [arXiv:1103.2774](https://arxiv.org/abs/1103.2774).
- N. Wiebe, C. Granade, *Can small quantum systems learn?* (success probability of sequential Bayesian updates by rejection sampling), [arXiv:1512.03145](https://arxiv.org/abs/1512.03145).

- T. J. Yoder, G. H. Low, I. L. Chuang, *Fixed-point quantum search with an optimal number of queries*,
  [arXiv:1409.3305](https://arxiv.org/abs/1409.3305) (fixed-point amplitude amplification, used in `demos/03`).

## Cost of loading Gaussian states
- A. Falcó, D. Falcó-Pomares, H. G. Matthies, *A Rigorous and Self-Contained Proof of the Grover-Rudolph State
  Preparation Algorithm*, [arXiv:2601.17930](https://arxiv.org/abs/2601.17930) (2026). Suggested by the
  instructor; reading notes in [`grover_rudolph_notes.md`](grover_rudolph_notes.md).
- *The problem with Grover-Rudolph state preparation for quantum Monte-Carlo*, [arXiv:2101.02240](https://arxiv.org/abs/2101.02240).
- *A simpler Gaussian state-preparation*, [arXiv:2508.03987](https://arxiv.org/abs/2508.03987).
- *Efficient Gaussian state preparation in quantum circuits*, [arXiv:2507.20317](https://arxiv.org/abs/2507.20317).
- Gaussian and Laplace loading on IBM hardware, [arXiv:2310.05044](https://arxiv.org/abs/2310.05044).

## PennyLane demos (step 1 of the assignment, worked through in `demos/`)
- [How to use quantum arithmetic operators](https://pennylane.ai/qml/demos/tutorial_how_to_use_quantum_arithmetic_operators)
- [Basic arithmetic with the quantum Fourier transform (QFT)](https://pennylane.ai/qml/demos/tutorial_qft_arithmetics)
- [Intro to amplitude amplification](https://pennylane.ai/qml/demos/tutorial_intro_amplitude_amplification)
