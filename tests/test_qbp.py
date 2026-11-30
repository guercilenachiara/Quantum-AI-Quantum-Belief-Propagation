"""Automatic checks for the qbp package.

Run from the repository root with:  python -m pytest tests

Each test checks a node or the encoding against an exact reference, so a change that
breaks something is caught before it reaches the notebooks.
"""

import numpy as np
import pennylane as qml
import pytest

from qbp import Grid, addition_closed, decode, equality_closed, gaussian_probs, grid_around, scaling_closed
from qbp.encoding import ENCODINGS, gr_angles, grover_rudolph, grover_rudolph_gray, prepare
from qbp.nodes import addition_node, equality_node, equality_node_sampled, scaling_node

dev = qml.device("default.qubit")


def state_of(load, p, n):
    @qml.qnode(dev)
    def circuit():
        load(p, list(range(n)))
        return qml.state()

    return circuit()


# ---------------------------------------------------------------- encoding

def test_paper_example_angles():
    """Triangle density, n = 3: the angles of arXiv:2601.17930, Section 5.1."""
    edges = np.linspace(0, 1, 9)
    cdf = np.where(edges <= 0.5, 2 * edges**2, 1 - 2 * (1 - edges) ** 2)
    angles = gr_angles(np.diff(cdf))
    assert np.allclose(angles[0], [np.pi / 4])
    assert np.allclose(angles[1], [np.pi / 3, np.pi / 6])
    assert np.allclose(angles[2], [np.pi / 3, np.arccos(np.sqrt(15) / 6),
                                   np.arccos(np.sqrt(21) / 6), np.pi / 6])


@pytest.mark.parametrize("n", [1, 2, 3, 5, 6])
@pytest.mark.parametrize("load", [grover_rudolph, grover_rudolph_gray])
def test_grover_rudolph_amplitudes(n, load):
    """Both Grover-Rudolph circuits prepare sum_k sqrt(p_k)|k>, also with empty grid points."""
    rng = np.random.default_rng(n)
    p = rng.random(2**n) ** 3
    p[rng.random(2**n) < 0.2] = 0.0
    p[0] += 1e-3
    p /= p.sum()
    assert np.allclose(state_of(load, p, n), np.sqrt(p), atol=1e-10)


@pytest.mark.parametrize("encoding", ENCODINGS)
def test_prepare_matches_stateprep(encoding):
    grid = grid_around(1.0, 0.5, 5)
    p = gaussian_probs(1.0, 0.5, *grid)
    state = state_of(lambda q, w: prepare(q, w, encoding), p, 5)
    assert np.allclose(state, np.sqrt(p), atol=1e-10)


def test_prepare_rejects_unknown_encoding():
    with pytest.raises(ValueError):
        state_of(lambda q, w: prepare(q, w, "magic"), np.ones(4) / 4, 2)


# ---------------------------------------------------------------- addition node

@pytest.mark.parametrize("encoding", ENCODINGS)
def test_addition_node(encoding):
    mx, vx, my, vy = 1.0, 0.5, 2.0, 0.3
    n, delta = 5, 0.2
    gx = Grid(mx - 0.5 * delta * (2**n - 1), delta, n)
    gy = Grid(my - 0.5 * delta * (2**n - 1), delta, n)
    px, py = gaussian_probs(mx, vx, *gx), gaussian_probs(my, vy, *gy)
    pz, gz = addition_node(px, gx, py, gy, encoding=encoding)

    # exact: the output is the convolution of the input distributions
    assert np.allclose(pz[: 2 ** (n + 1) - 1], np.convolve(px, py), atol=1e-12)
    # against the closed form, up to the discretization error of the inputs
    mean, var = decode(pz, *gz)
    m_ref, v_ref = addition_closed(mx, vx, my, vy)
    assert abs(mean - m_ref) < 1e-3 and abs(var - v_ref) / v_ref < 1e-2


def test_addition_node_needs_same_spacing():
    with pytest.raises(ValueError):
        addition_node(np.ones(4) / 4, Grid(0, 0.1, 2), np.ones(4) / 4, Grid(0, 0.2, 2))


# ---------------------------------------------------------------- scaling node

@pytest.mark.parametrize("a", [-1.5, -0.2, 0.5, 2.0])
@pytest.mark.parametrize("method", ["flip", "relabel"])
@pytest.mark.parametrize("encoding", ENCODINGS)
def test_scaling_node(a, method, encoding):
    my, vy = 2.0, 0.3
    grid = grid_around(my, vy, 5)
    py = gaussian_probs(my, vy, *grid)
    pz, gz = scaling_node(a, py, grid, method=method, encoding=encoding)

    m_y, v_y = decode(py, *grid)
    m_z, v_z = decode(pz, *gz)
    assert np.isclose(m_z, a * m_y, atol=1e-12) and np.isclose(v_z, a**2 * v_y, atol=1e-12)
    m_ref, v_ref = scaling_closed(a, my, vy)
    assert abs(m_z - m_ref) < 1e-9 and abs(v_z - v_ref) / v_ref < 1e-3
    if method == "flip":
        assert gz.delta > 0


def test_scaling_node_rejects_zero():
    with pytest.raises(ValueError):
        scaling_node(0.0, np.ones(4) / 4, Grid(0, 1, 2))


# ---------------------------------------------------------------- equality node

def _equality_setup(mx=1.0, vx=0.5, my=2.0, vy=1.0, n=6):
    grid = grid_around(0.5 * (mx + my), max(vx, vy), n, width=5.0)
    return grid, gaussian_probs(mx, vx, *grid), gaussian_probs(my, vy, *grid)


@pytest.mark.parametrize("encoding", ENCODINGS)
def test_equality_node_exact(encoding):
    """Output = normalized product of the inputs; p_succ = overlap sum px * py."""
    grid, px, py = _equality_setup()
    pz, p_succ = equality_node(px, py, grid, encoding=encoding)
    product = px * py
    assert np.allclose(pz, product / product.sum(), atol=1e-12)
    assert np.isclose(p_succ, product.sum(), atol=1e-12)


@pytest.mark.parametrize("mx, vx, my, vy", [(1.0, 0.5, 2.0, 1.0), (0.0, 1.0, 0.0, 1.0), (-1.0, 0.3, 1.5, 2.0)])
def test_equality_node_closed_form(mx, vx, my, vy):
    grid, px, py = _equality_setup(mx, vx, my, vy)
    pz, _ = equality_node(px, py, grid)
    mean, var = decode(pz, *grid)
    m_ref, v_ref = equality_closed(mx, vx, my, vy)
    assert abs(mean - m_ref) < 1e-6 and abs(var - v_ref) / v_ref < 1e-4


def test_equality_node_sampled():
    """With shots: the kept fraction and the decoded mean agree with the exact node within the noise."""
    grid, px, py = _equality_setup()
    shots = 50_000
    pz_exact, p_succ = equality_node(px, py, grid)
    pz_est, n_kept = equality_node_sampled(px, py, grid, shots, seed=3)
    sd_kept = np.sqrt(shots * p_succ * (1 - p_succ))
    assert abs(n_kept - shots * p_succ) < 5 * sd_kept
    m_exact, v_exact = decode(pz_exact, *grid)
    m_est, _ = decode(pz_est, *grid)
    assert abs(m_est - m_exact) < 5 * np.sqrt(v_exact / n_kept)


def test_equality_node_needs_same_grid():
    grid = Grid(0.0, 0.1, 3)
    with pytest.raises(ValueError):
        equality_node(np.ones(8) / 8, np.ones(4) / 4, grid)


# ---------------------------------------------------------------- adders

def test_qft_adder_equals_outadder():
    rng = np.random.default_rng(5)
    for nx, ny in [(3, 3), (4, 2), (5, 3)]:
        px, py = rng.random(2**nx), rng.random(2**ny)
        px, py = px / px.sum(), py / py.sum()
        gx, gy = Grid(0.0, 0.1, nx), Grid(1.0, 0.1, ny)
        p_qft, _ = addition_node(px, gx, py, gy, adder="qft")
        p_lib, _ = addition_node(px, gx, py, gy, adder="pennylane")
        assert np.allclose(p_qft, p_lib, atol=1e-12)


# ---------------------------------------------------------------- Kalman filter

from qbp.kalman import kalman_closed, kalman_hybrid, kalman_step  # noqa: E402
from qbp.shots import rms_error, sample_node  # noqa: E402


def test_kalman_one_step_exact():
    step = kalman_step(1.0, 0.5, 5.8)
    (m_ref, v_ref), = kalman_closed([5.8])
    m, v = step["posterior"]
    assert abs(m - m_ref) < 1e-6 and abs(v - v_ref) / v_ref < 1e-5
    mp, vp = step["prediction"]
    assert abs(mp - 5.0) < 1e-9 and abs(vp - 0.51) < 1e-5


def test_kalman_several_steps_exact():
    ys = [5.8, 10.1, 13.7]
    for step, (m_ref, v_ref) in zip(kalman_hybrid(ys), kalman_closed(ys)):
        m, v = step["posterior"]
        assert abs(m - m_ref) < 1e-6 and abs(v - v_ref) / v_ref < 1e-5


def test_kalman_step_with_shots():
    rng = np.random.default_rng(0)
    step = kalman_step(1.0, 0.5, 5.8, shots=20_000, rng=rng)
    (m_ref, v_ref), = kalman_closed([5.8])
    m, v = step["posterior"]
    assert abs(m - m_ref) < 5 * np.sqrt(v_ref / step["kept_shots"])


def test_simulate_car_statistics():
    from qbp.kalman import MU_U, VAR_Y, simulate_car
    xs, ys = simulate_car(2000, np.random.default_rng(3), outliers={5: 100.0})
    steps = np.diff(np.concatenate([[1.0], xs]))
    assert abs(steps.mean() - MU_U) < 0.01                    # sd of the mean: 0.1 / sqrt(2000)
    noise = np.delete(ys - xs, 4)
    assert abs(noise.var() - VAR_Y) < 0.3
    assert ys[4] - xs[4] > 90                                 # the outlier is added at step 5


def test_kalman_step_fails_cleanly_with_too_few_shots():
    from qbp.kalman import FilterFailure
    # y far from the prediction: p_succ ~ 1e-9, so 100 shots keep nothing
    with pytest.raises(FilterFailure):
        kalman_step(1.0, 0.5, 20.0, shots=100, rng=np.random.default_rng(0))


# ---------------------------------------------------------------- shot analysis helpers

def test_sample_node_keeps_fraction():
    rng = np.random.default_rng(1)
    kept = [sample_node(np.ones(8) / 8, 10_000, rng, p_succ=0.2)[1] for _ in range(20)]
    assert abs(np.mean(kept) - 2000) < 5 * np.sqrt(10_000 * 0.2 * 0.8 / 20)


def test_rms_error_scales_like_inverse_sqrt_shots():
    grid = grid_around(0.0, 1.0, 6)
    p = gaussian_probs(0.0, 1.0, *grid)
    ref = decode(p, *grid)
    rms_m, _, failed = rms_error(p, grid, ref, [1_000, 100_000], 200, np.random.default_rng(2))
    assert np.all(failed == 0)
    assert 7 < rms_m[0] / rms_m[1] < 13          # sqrt(100) = 10


# ---------------------------------------------------------------- amplitude amplification

from qbp.amplification import (amplified_equality_node, amplified_success,  # noqa: E402
                               applications_per_kept_shot, optimal_iterations)


def _equality_example():
    lo, dl, _ = grid_around(1.5, 1.0, 6, width=5.0)
    g = Grid(lo, dl, 6)
    return gaussian_probs(1.0, 0.5, *g), gaussian_probs(2.0, 1.0, *g), g


def test_amplified_success_matches_circuit():
    px, py, g = _equality_example()
    _, p_succ = equality_node(px, py, g)
    for k in range(7):
        out = amplified_equality_node(px, py, g, iterations=k)
        assert abs(out["p_kept"] - amplified_success(p_succ, k)) < 1e-10


def test_amplification_does_not_change_the_output():
    px, py, g = _equality_example()
    pz, _ = equality_node(px, py, g)
    out = amplified_equality_node(px, py, g)
    assert np.allclose(out["pz"], pz, atol=1e-12)
    assert out["iterations"] == 4 and out["p_kept"] > 0.97


@pytest.mark.parametrize("encoding", ["stateprep", "grover_rudolph"])
def test_amplified_node_encodings_agree(encoding):
    px, py, g = _equality_example()
    fast = amplified_equality_node(px, py, g, iterations=2)
    slow = amplified_equality_node(px, py, g, iterations=2, encoding=encoding)
    assert np.allclose(fast["pz"], slow["pz"], atol=1e-10)
    assert abs(fast["p_kept"] - slow["p_kept"]) < 1e-10


def test_optimal_iterations_is_optimal():
    for p in [0.3, 0.05, 1e-3, 4e-6]:
        k = optimal_iterations(p)
        best = max(range(k + 3), key=lambda j: amplified_success(p, j))
        assert amplified_success(p, k) >= amplified_success(p, best) - 1e-12
        assert amplified_success(p, k) > 1 - 4 * p          # close to 1 for small p


def test_quadratic_saving():
    p = 1e-4
    assert abs(applications_per_kept_shot(p, 0) - 1e4) < 1e-6
    assert abs(applications_per_kept_shot(p) - np.pi / (2 * np.sqrt(p))) / (np.pi / (2 * np.sqrt(p))) < 0.02


def test_kalman_with_amplification_matches_closed_form():
    ys = [5.8, 10.1, 18.0]                          # the last observation is an outlier
    plain, amp = kalman_hybrid(ys), kalman_hybrid(ys, amplify=True)
    for s_plain, s_amp, (m_ref, v_ref) in zip(plain, amp, kalman_closed(ys)):
        m, v = s_amp["posterior"]
        assert abs(m - m_ref) < 1e-6 and abs(v - v_ref) / v_ref < 1e-5
        assert abs(s_amp["p_succ"] - s_plain["p_succ"]) < 1e-12
        assert s_amp["p_kept"] > 0.9 and s_amp["iterations"] == optimal_iterations(s_plain["p_succ"])


# ---------------------------------------------------------------- hardware noise

from itertools import product  # noqa: E402

from qbp.amplification import grover_angle  # noqa: E402
from qbp.noise import count_cnot, equality_gates, noisy_equality_node, noisy_probs  # noqa: E402


def _noise_example(y=5.8, n=3):
    g = grid_around(0.5 * (5.0 + y), 2.0, n, width=2.5)
    return gaussian_probs(5.0, 0.51, *g), gaussian_probs(y, 2.0, *g), g


@pytest.mark.parametrize("k", [0, 1, 3])
@pytest.mark.parametrize("work", [False, True])
def test_noisy_node_without_noise_is_exact(k, work):
    px, py, g = _noise_example()
    out = noisy_equality_node(px, py, g, 0.0, k, work)
    p_succ = np.sum(px * py)
    assert out["tv"] < 1e-9
    assert abs(out["p_kept"] - np.sin((2 * k + 1) * grover_angle(p_succ)) ** 2) < 1e-9


@pytest.mark.parametrize("k, work", [(0, False), (1, False), (1, True)])
def test_noise_matches_default_mixed(k, work):
    px, py, g = _noise_example()
    ops, q = equality_gates(px, py, g.n, k, work)
    p2 = 0.02
    paulis = [np.eye(2)] + [qml.matrix(P(0)) for P in (qml.PauliX, qml.PauliY, qml.PauliZ)]
    kraus = [np.sqrt(1 - p2 if (i, j) == (0, 0) else p2 / 15) * np.kron(paulis[i], paulis[j])
             for i, j in product(range(4), repeat=2)]

    @qml.qnode(qml.device("default.mixed", wires=q))
    def circuit():
        for op in ops:
            qml.apply(op)
            if op.name == "CNOT":
                qml.QubitChannel(kraus, wires=op.wires)
        return qml.probs(wires=range(q))

    assert np.allclose(circuit(), noisy_probs(ops, q, p2), atol=1e-12)


def test_full_depolarization_gives_uniform_output():
    px, py, g = _noise_example()
    out = noisy_equality_node(px, py, g, 15 / 16)
    assert np.allclose((out["mean"], out["var"]), decode(np.ones(8) / 8, *g))
    ideal = px * py / np.sum(px * py)
    assert abs(out["tv"] - np.sum(np.maximum(1 / 8 - ideal, 0))) < 1e-12      # tv counts the excess once
    assert np.allclose(out["pz"], 1 / 8) and abs(out["p_kept"] - 1 / 8) < 1e-12


def test_work_qubit_shortens_the_circuit():
    px, py, g = _noise_example()
    assert count_cnot(equality_gates(px, py, g.n, 1, True)[0]) < count_cnot(equality_gates(px, py, g.n, 1)[0])


@pytest.mark.parametrize("k, expected", [(0, 130), (1, 1894), (4, 7186)])
def test_noise_circuit_has_the_cnot_count_of_the_amplified_node(k, expected):
    """Without a work qubit the noisy circuit must be the one counted in notebooks/05, section 3.3."""
    g = grid_around(0.0, 1.0, 6)
    px, py = gaussian_probs(-0.5, 1.0, *g), gaussian_probs(0.5, 1.0, *g)
    assert count_cnot(equality_gates(px, py, 6, k)[0]) == expected


# ---------------------------------------------------------------- realistic noise (experiments/noise)

import os  # noqa: E402
import sys  # noqa: E402

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "experiments", "noise"))
import realistic  # noqa: E402


@pytest.mark.parametrize("k, work", [(0, False), (1, False), (1, True)])
@pytest.mark.parametrize("kw", [dict(), dict(T1=20.0, T2=30.0, xi=0.1, burst=0.005, ro=0.02)])
def test_realistic_noise_matches_default_mixed(k, work, kw):
    px, py, g = _noise_example()
    ops, q = equality_gates(px, py, g.n, k, work)
    p2, X = 0.005, qml.matrix(qml.PauliX(0))
    paulis = [np.eye(2), X, qml.matrix(qml.PauliY(0)), qml.matrix(qml.PauliZ(0))]
    kraus = [np.sqrt(1 - p2 if (i, j) == (0, 0) else p2 / 15) * np.kron(paulis[i], paulis[j])
             for i, j in product(range(4), repeat=2)]
    ro, burst, xi = kw.get("ro", 0), kw.get("burst", 0), kw.get("xi", 0)
    flip = np.array([[1.0]])
    for _ in range(q):
        flip = np.kron(flip, X)
    burst_kraus = [np.sqrt(1 - burst) * np.eye(2**q), np.sqrt(burst) * flip]

    @qml.qnode(qml.device("default.mixed", wires=q))
    def circuit():
        for layer in realistic.layers(ops, q):
            two = any(o.name == "CNOT" for o in layer)
            for o in layer:
                qml.apply(o)
                if o.name != "CNOT":
                    continue
                qml.QubitChannel(kraus, wires=o.wires)
                if xi:
                    for s in o.wires:
                        for nb in (s - 1, s + 1):
                            if 0 <= nb < q and nb not in o.wires:
                                qml.IsingZZ(xi, wires=[s, nb])
                if burst:
                    qml.QubitChannel(burst_kraus, wires=range(q))
            if "T1" in kw:
                dt = 0.1 if two else 0.02
                for w in range(q):
                    qml.AmplitudeDamping(1 - np.exp(-dt / kw["T1"]), wires=w)
                    qml.PhaseDamping(1 - np.exp(-2 * dt * (1 / kw["T2"] - 1 / (2 * kw["T1"]))), wires=w)
        for w in range(2 * g.n):
            qml.BitFlip(ro, wires=w)
        return qml.probs(wires=range(q))

    ref = circuit().reshape(8, 8, -1).sum(2)
    assert np.allclose(realistic.sim(ops, q, g.n, p2, **kw), ref, atol=1e-12)


@pytest.mark.parametrize("work", [False, True])
def test_line_routing_keeps_the_state_and_only_couples_neighbours(work):
    px, py, g = _noise_example()
    ops, q = equality_gates(px, py, g.n, 1, work)
    routed, pos = realistic.line(ops, q)
    assert all(abs(o.wires[0] - o.wires[1]) == 1 for o in routed if o.name == "CNOT")
    back = noisy_probs(routed, q, 0.0).reshape((2,) * q).transpose(pos).reshape(-1)
    assert np.allclose(back, noisy_probs(ops, q, 0.0), atol=1e-10)


# ---------------------------------------------------------------- fully quantum chain

from qbp.chain import Window, ancilla_equality_node, chain_step, in_place_adder, likelihood_rotation, step_kraus  # noqa: E402
from qbp.kalman import M0, MU_U, V0, VAR_U, VAR_Y, centered_grid, kalman_closed, kalman_fully_quantum, simulate_car  # noqa: E402


@pytest.mark.parametrize("method", ["ancilla", "register"])
def test_chain_step_is_exact_although_the_output_is_entangled(method):
    d = 0.25
    gx, gu = Grid(-1.0, d, 3), Grid(-0.5, d, 2)
    px, pu = gaussian_probs(0.0, 0.2, *gx), gaussian_probs(0.0, 0.05, *gu)
    out = chain_step(px, gx, pu, gu, 0.5, 0.3, method)
    pred = np.zeros(16)
    pred[:11] = np.convolve(px, pu)
    lik = gaussian_probs(0.5, 0.3, *out["grid"])
    assert np.allclose(out["pz"], pred * lik / np.sum(pred * lik), atol=1e-12)
    scale = lik.max() if method == "ancilla" else 1.0
    assert abs(out["p_succ"] - np.sum(pred * lik) / scale) < 1e-12
    assert out["qubits"] == 3 + 2 + 4 + (1 if method == "ancilla" else 4)
    assert out["entropy"] > 1.0


@pytest.mark.parametrize("encoding", ENCODINGS)
def test_ancilla_equality_node_equals_the_register_one(encoding):
    px, py, g = _equality_example()
    pz, p_reg = equality_node(px, py, g)
    pa, p_anc = ancilla_equality_node(px, py, g, encoding)
    assert np.allclose(pa, pz, atol=1e-10)
    assert abs(p_anc - p_reg / py.max()) < 1e-10 and p_anc > 10 * p_reg


def test_reusing_qubits_equals_the_coherent_circuit():
    ys, n, d = [5.8, 10.1], 5, 0.2
    gx, gu = Grid(1 - 0.5 * d * 31, d, n), centered_grid(MU_U, VAR_U, d, 3.0)
    px, pu = gaussian_probs(M0, V0, *gx), gaussian_probs(MU_U, VAR_U, *gu)
    w, liks, xw = Window(gx), [], list(range(n))
    for y in ys:
        w.advance(gu)
        liks.append(np.exp(-((w.points - y) ** 2) / (2 * VAR_Y)))

    @qml.qnode(qml.device("default.qubit", wires=n + 2 + 2 * gu.n))
    def coherent():
        qml.StatePrep(np.sqrt(px), wires=xw)
        for t in range(2):
            uw = list(range(n + 2 + t * gu.n, n + 2 + (t + 1) * gu.n))
            qml.StatePrep(np.sqrt(pu), wires=uw)
            in_place_adder(xw, uw)
            likelihood_rotation(liks[t], xw, n + t)
        return qml.probs(wires=xw + [n, n + 1])

    rho = np.outer(np.sqrt(px), np.sqrt(px))
    for lik in liks:
        rho = sum(k @ rho @ k.conj().T for k in step_kraus(pu, lik, n, gu.n))
    assert np.allclose(coherent().reshape(2**n, 4)[:, 3], np.real(np.diagonal(rho)), atol=1e-12)


def test_fully_quantum_filter_matches_closed_form():
    ys = simulate_car(3, np.random.default_rng(1))[1]
    out = kalman_fully_quantum(ys)
    assert np.allclose(out["posterior"], kalman_closed(ys), atol=1e-5)
    assert out["qubits"] == 12 and out["trace_outside"] < 1e-5
    assert np.allclose(out["p_total"], np.cumprod(out["p_step"]))
    prior = [(M0, V0)] + kalman_closed(ys)[:-1]
    for (m, v), y, p in zip(prior, ys, out["p_step"]):       # p_step is conditional on the steps before
        s2 = v + VAR_U + VAR_Y
        assert abs(p - np.sqrt(VAR_Y / s2) * np.exp(-(m + MU_U - y) ** 2 / (2 * s2))) < 1e-3


# ---------------------------------------------------------------- Fisher information (extension)

from qbp.fisher import (classical_fisher, equality_outcomes, full_measurement_outcomes,  # noqa: E402
                        histogram_product_mean, message_state, phase_message_state,
                        posterior_mean_rms, quantum_fisher)


def test_fisher_of_a_gaussian_message():
    """Mean: F = 1/v; variance: F = 1/(2 v^2), from the probabilities of a fine grid."""
    m, v = 0.3, 0.7
    grid = grid_around(m, v, 8, width=6.0)
    assert np.isclose(classical_fisher(lambda t: gaussian_probs(t, v, *grid), m), 1 / v, rtol=1e-4)
    assert np.isclose(classical_fisher(lambda t: gaussian_probs(m, t, *grid), v), 1 / (2 * v**2), rtol=1e-4)


@pytest.mark.parametrize("encoding", ENCODINGS)
def test_basis_measurement_reaches_the_quantum_fisher_information(encoding):
    """Real amplitudes: F_C of the computational basis equals F_Q of the loaded state."""
    m, v = 1.0, 0.5
    grid = grid_around(m, v, 5, width=5.0)
    state = lambda t: message_state(t, v, grid, encoding)
    f_q = quantum_fisher(state, m)
    f_c = classical_fisher(lambda t: np.abs(state(t)) ** 2, m)
    assert np.isclose(f_q, f_c, rtol=1e-5) and np.isclose(f_q, 1 / v, rtol=1e-3)


def test_phase_encoding_is_invisible_to_the_basis_measurement():
    grid = grid_around(0.0, 1.0, 5, width=5.0)
    p = gaussian_probs(0.0, 1.0, *grid)
    state = lambda t: phase_message_state(t, p, grid)
    assert np.isclose(quantum_fisher(state, 0.2), 4 * decode(p, *grid)[1], rtol=1e-6)
    assert classical_fisher(lambda t: np.abs(state(t)) ** 2, 0.2) < 1e-12


def test_equality_outcomes_sum_to_one_and_match_the_node():
    grid, px, py = _equality_setup()
    for k in (0, 2):
        out = equality_outcomes(px, py, k)
        assert np.isclose(out.sum(), 1.0)
    pz, p_succ = equality_node(px, py, grid)
    out = equality_outcomes(px, py, 0)
    assert np.isclose(out[-1], 1 - p_succ) and np.allclose(out[:-1] / p_succ, pz)
    assert np.isclose(full_measurement_outcomes(px, py).sum(), 1.0)


def test_histogram_product_mean_is_exact_with_exact_histograms():
    grid, px, py = _equality_setup()
    pz, _ = equality_node(px, py, grid)
    assert np.isclose(histogram_product_mean(px, py, grid), decode(pz, *grid)[0])


def test_posterior_mean_rms_reaches_the_expected_error():
    """Post-selection: RMS about sqrt(v_post / (budget p_succ))."""
    grid, px, py = _equality_setup()
    pz, p_succ = equality_node(px, py, grid)
    v_post = decode(pz, *grid)[1]
    res = posterior_mean_rms(px, py, grid, 20_000, 300, np.random.default_rng(4))
    expected = np.sqrt(v_post / (20_000 * p_succ))
    assert 0.8 < res["post-selection"][0] / expected < 1.2
    assert all(res[name][1] == 0 for name in ("post-selection", "amplified", "histogram product", "gaussian plug-in"))


# ---------------------------------------------------------------- IBM hardware (extension)

from qbp.hardware import counts_to_joint, equality_qiskit, mitigate_readout, noise_case  # noqa: E402


@pytest.mark.parametrize("k, work", [(0, False), (1, True)])
def test_qiskit_circuit_matches_the_node(k, work):
    """The Qiskit version of the node, read with our bit order, gives the same distribution as qbp."""
    from qiskit.quantum_info import Statevector

    g, px, py = noise_case(9.7)
    qc = equality_qiskit(px, py, 3, k, work)
    probs = Statevector(qc.remove_final_measurements(inplace=False)).probabilities_dict()
    q = qc.num_qubits
    # keep only the 6 data qubits (Qiskit strings: last qubit first) and use the bit order of counts
    data = {}
    for key, p in probs.items():
        bits = key[::-1][:6][::-1]
        data[bits] = data.get(bits, 0.0) + p
    joint = counts_to_joint(data, 3)
    out = equality_outcomes(px, py, k)
    assert np.allclose(joint[:, 0], out[:-1], atol=1e-10)
    if k == 0:
        expected = np.zeros((8, 8))
        for i in range(8):
            for j in range(8):
                expected[i, i ^ j] = px[i] * py[j]
        assert np.allclose(joint, expected, atol=1e-10)
    assert q == 6 + int(work)


def test_readout_mitigation_inverts_known_errors():
    rng = np.random.default_rng(8)
    true = rng.random((8, 8)); true /= true.sum()
    rates = [(0.01 * (w + 1), 0.02 * (w + 1)) for w in range(6)]
    noisy = true.reshape((2,) * 6)
    for w, (p10, p01) in enumerate(rates):
        A = np.array([[1 - p10, p01], [p10, 1 - p01]])
        noisy = np.moveaxis(np.tensordot(A, noisy, axes=(1, w)), 0, w)
    assert np.allclose(mitigate_readout(noisy.reshape(8, 8), rates), true, atol=1e-12)
