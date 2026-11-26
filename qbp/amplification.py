"""Extension: amplitude amplification for the equality node.

Goal: raise the fraction of usable shots of the equality node from p_succ to close
to 1, with about pi / (4 * sqrt(p_succ)) Grover iterations instead of ~1 / p_succ
repetitions.

Owner: person A.
See the PennyLane demo "Intro to amplitude amplification" (qml.AmplitudeAmplification)
and Low, Yoder, Chuang, PRA 89, 062315 (2014).
"""


def amplified_equality_node(px, py, grid, iterations=None):
    """Equality node with amplitude amplification.

    TODO (person A). Returns (pz, p_succ_amplified, iterations).
    """
    raise NotImplementedError
