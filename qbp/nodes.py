"""Belief propagation nodes as quantum circuits.

Every node takes probability vectors on grids and returns the output probabilities
together with the output grid, so nodes can be chained and checked against the
closed-form rules in qbp.grid.

Owner: person A (scaling, equality). The addition node comes from the starter notebook.
"""

import numpy as np
import pennylane as qml

from .grid import Grid


def addition_node(px, grid_x: Grid, py, grid_y: Grid):
    """Quantum addition node z = x + y (notebook section 2).

    Both grids must have the same spacing delta. Uses qml.OutAdder on
    |i>|j>|0> -> |i>|j>|i+j>; the output register has one extra qubit so i + j
    never wraps around.

    Returns (pz, grid_z).
    """
    if not np.isclose(grid_x.delta, grid_y.delta):
        raise ValueError("addition_node needs the same grid spacing for x and y")
    nx, ny = grid_x.n, grid_y.n
    n_out = max(nx, ny) + 1
    xw = list(range(nx))
    yw = list(range(nx, nx + ny))
    ow = list(range(nx + ny, nx + ny + n_out))
    dev = qml.device("default.qubit", wires=nx + ny + n_out)

    @qml.qnode(dev)
    def circuit():
        qml.StatePrep(np.sqrt(px), wires=xw)
        qml.StatePrep(np.sqrt(py), wires=yw)
        qml.OutAdder(xw, yw, ow)
        return qml.probs(wires=ow)

    grid_z = Grid(grid_x.lo + grid_y.lo, grid_x.delta, n_out)
    return circuit(), grid_z


def scaling_node(a, py, grid_y: Grid):
    """Scaling node z = a * y (notebook section 3).

    TODO (person A): work out what happens to the probabilities and to the grid.
    Returns (pz, grid_z).
    """
    raise NotImplementedError


def equality_node(px, py, grid: Grid):
    """Equality node z = x = y (notebook section 4): normalized product of two messages.

    Both messages must be on the same grid.

    TODO (person A): design and implement the circuit.
    Returns (pz, p_succ): output probabilities on `grid` and the fraction of
    shots that can be used.
    """
    raise NotImplementedError
