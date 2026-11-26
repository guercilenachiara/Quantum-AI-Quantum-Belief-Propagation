"""The paper's car-tracking Kalman filter (notebook section 5 and extensions).

Model: x_t = x_{t-1} + u_t, u_t ~ N(4, 0.01), y_t ~ N(x_t, 2), prior x_0 ~ N(1, 0.5).
One step: predict with the addition node, update with the equality node.

Owner: person B.
"""

from .grid import addition_closed, equality_closed

# Parameters of the paper's example
M0, V0 = 1.0, 0.5        # prior
MU_U, VAR_U = 4.0, 0.01  # driving force
VAR_Y = 2.0              # observation noise


def kalman_closed(ys, m0=M0, v0=V0, mu_u=MU_U, var_u=VAR_U, var_y=VAR_Y):
    """Closed-form Kalman filter. Returns a list of (mean, variance) after each step."""
    m, v = m0, v0
    out = []
    for y in ys:
        m, v = addition_closed(m, v, mu_u, var_u)   # predict
        m, v = equality_closed(m, v, y, var_y)      # update
        out.append((m, v))
    return out


def kalman_hybrid(ys, n_qubits, shots=None):
    """Quantum filter with decode / re-encode between nodes.

    TODO (person B). Returns a list of (mean, variance) after each step.
    """
    raise NotImplementedError


def kalman_fully_quantum(ys, n_qubits):
    """Quantum filter without decoding in between: nodes act directly on the
    previous output register.

    TODO (person B). Report the number of qubits and the overall success probability.
    """
    raise NotImplementedError
