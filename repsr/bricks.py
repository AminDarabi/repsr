# Copyright (c) 2024-2026 Amin Darabi
# SPDX-License-Identifier: BSD-2-Clause
#
# This project started as a course project (IFT6113, Université de Montréal,
# Fall 2024) and has been developed further since then.
"""Grids near a surface, stored in bricks of 8^3 nodes.

Every depth of the octree of :mod:`repsr.psr` is a grid. The coarse ones are
complete, and of the finer ones only the part near the samples is needed. The
grid is cut into bricks of 8^3 nodes, and only the ones which are needed exist.

Along an axis, counted from the first node of a brick (a cell has the number,
and the place in the arrays, of its lowest corner):

    cells            -2  -1   0   1   2   3   4   5   6   7   8
    nodes              -1   0   1   2   3   4   5   6   7   8
                            [- the own ones of the brick --]
    coarser nodes  -1       0       1       2       3       4

The hat function of a node reaches the nodes beside it, and the quadratic
B-splines of the two cells on both sides. So an operation needs, *around* a
brick, a function at the nodes -1 .. 8 or a field of vectors at the cells -2
.. 8; and what these get from the coarser depth is at its nodes -1 .. 4, or its
cells -2 .. 4 (4 more when the brick is the second half of its parent along the
axis). The arrays of a depth with n bricks have a column for every brick:

    function at the nodes      (512, n + 1)       last column: no brick, zero
    vectors at the cells       (3 * 512, n + 1)   all the x, the y, the z
    function around bricks     (1000, n)          first the own 512 nodes
    vectors around bricks      (3 * 1331, n)      x, y, z: each as above

Most operations are two steps: take the values around the bricks, and multiply
them with a small sparse matrix, the same for all the bricks (the Kronecker
product of the filters along the three axes). So there is no stiffness matrix
of a whole grid, and no search for the neighbours of a node. The bricks are
worked on in blocks, in threads (most calls of NumPy and SciPy use one core,
and release the GIL): the arrays of a block fit in the cache of a core.
"""

from collections.abc import Callable, Sequence
from functools import cached_property

import numpy as np
import scipy.sparse as sps

from repsr.utility import Boundary, in_threads

SIDE = 8                # nodes of a brick along an axis. Not to be changed:
                        # x >> 3 is the brick of a node, x & 7 its place there.
                        # 4 is about as fast; 16 is slower: emptier bricks
NODES = SIDE ** 3
AROUND = (SIDE + 2) ** 3   # the nodes -1 .. 8 along every axis
_BLOCK = 128            # bricks: larger blocks do not fit in the cache


def cube(coordinates: Sequence[int]) -> np.ndarray:
    """All the points with these coordinates, ``(n, 3)``, z the fastest."""
    return np.stack(np.meshgrid(
        *3 * [coordinates], indexing="ij"), -1).reshape(-1, 3)


CORNERS = cube(range(2))         # of a cell
OFFSETS = cube(range(-1, 2))     # a brick and its 26 neighbours


def in_blocks(
    function: Callable[[slice], object], n: int, size: int = _BLOCK,
) -> list:
    """Results of ``function`` for blocks of the numbers ``0 .. n - 1``.

    In threads. The blocks, and so the results, are the same for any number of
    threads. There is one empty block when ``n`` is 0.
    """
    return in_threads(function, [
        slice(i, min(i + size, n)) for i in range(0, max(n, 1), size)])


# ---- Places of nodes ----

def encode(ijk: np.ndarray) -> np.ndarray:
    """Integer keys of coordinates ``(..., 3)`` from -2 to 2^20."""
    x, y, z = np.moveaxis(ijk.astype(np.int64, copy=False) + 2, -1, 0)
    return (((x << 21) + y) << 21) + z


def _decode(keys: np.ndarray) -> np.ndarray:
    """Inverse of :func:`encode`."""
    mask = (1 << 21) - 1
    return np.stack([keys >> 42, keys >> 21 & mask, keys & mask], -1) - 2


def _locate(nodes: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Which brick has the ``nodes`` ``(..., 3)``, counted from a first one.

    Returns its number in ``OFFSETS``, and the number of the node in it.
    """
    x, y, z = np.moveaxis(nodes, -1, 0)
    return (((x >> 3) * 3 + (y >> 3)) * 3 + (z >> 3) + len(OFFSETS) // 2,
            ((x & 7) * SIDE + (y & 7)) * SIDE + (z & 7))


# Along an axis, counted from the first node of a brick: its own nodes, the
# nodes around it, and the cells whose splines the hats of its nodes reach.
_OWN = range(SIDE)
_NODES_AROUND, _CELLS_AROUND = range(-1, SIDE + 1), range(-2, SIDE + 1)


class _Around:
    """Order of the values around a brick, with the coordinates ``along``.

    There are as many values as ``parts`` at every place. In the arrays, the
    own ones of the brick come first: they are copied at once, the others are
    looked up in the bricks beside it.
    """

    def __init__(self, parts: int, along: range) -> None:
        nodes = cube(along)
        own = np.isin(nodes, _OWN).all(1)
        self.parts, self.first, self.side = parts, along[0], len(along)
        self.order = np.argsort(~own, kind="stable")
        self.rank = np.argsort(self.order)
        self.nodes = nodes[self.order]
        # where the others are: the brick beside (in OFFSETS), its node
        self.others = _locate(self.nodes[NODES:])
        # what the brick needs of the coarser depth is around its parent: these
        # places there, for each of the 8 octants which the brick can be
        self.under = self.place(
            cube(range(self.first, 5))[:, None] + 4 * CORNERS)

    def place(self, nodes: np.ndarray) -> np.ndarray:
        """Places of ``nodes``, counted from the first one of the brick."""
        return self.rank[(nodes - self.first) @ [self.side ** 2, self.side, 1]]


# a function has its values at the nodes, a field its vectors at the cells
_FUNCTION, _FIELD = _Around(1, _NODES_AROUND), _Around(3, _CELLS_AROUND)
place_around = _FUNCTION.place


# ---- Filters along an axis, and their products ----

def _filter(
    to: Sequence[int], of: Sequence[int], weights: dict[int, float],
    ratio: int = 1,
) -> np.ndarray:
    """Matrix of a filter along an axis, from the places ``of`` to ``to``.

    The place i gets the value at j times ``weights[i - ratio * j]``. The
    ``ratio`` is 2 from a grid to the one which is twice as fine.
    """
    return np.array([[weights.get(i - ratio * j, 0) for j in of] for i in to],
                    dtype=np.float32)


def _product(x: np.ndarray, y: np.ndarray, z: np.ndarray) -> np.ndarray:
    return np.kron(np.kron(x, y), z)


# For hat functions (first-order B-splines) at the nodes of a grid of unit
# spacing: the integrals of the products of two of them (mass) and of their
# derivatives (stiffness); and of a hat function, or its derivative, times the
# quadratic B-splines of the cells around its node.
_MASS = _filter(_OWN, _NODES_AROUND, {-1: 1, 0: 4, 1: 1})           # times 1/6
_STIFF = _filter(_OWN, _NODES_AROUND, {-1: -1, 0: 2, 1: -1})
_VALUE = _filter(_OWN, _CELLS_AROUND, {-1: 1, 0: 11, 1: 11, 2: 1})  # 1/24
_SLOPE = _filter(_OWN, _CELLS_AROUND, {-1: -1, 0: -3, 1: 3, 2: 1})  # 1/6
# a hat function, and a quadratic B-spline, as sums of the ones half as wide
_HAT = {-1: 0.5, 0: 1.0, 1: 0.5}
_QUADRATIC = {-1: 0.25, 0: 0.75, 1: 0.75, 2: 0.25}

# <grad phi_m, grad u> at the 8^3 nodes m of a brick, from the values of u at
# the 10^3 nodes around it
STIFFNESS = sps.csr_array((
    _product(_STIFF, _MASS, _MASS) + _product(_MASS, _STIFF, _MASS) +
    _product(_MASS, _MASS, _STIFF))[:, _FUNCTION.order] / 36)
# <grad phi_m, V> from the vectors V at the cells -2 .. 8 around the brick
DIVERGENCE = sps.csr_array(np.hstack([
    _product(_SLOPE, _VALUE, _VALUE)[:, _FIELD.order],
    _product(_VALUE, _SLOPE, _VALUE)[:, _FIELD.order],
    _product(_VALUE, _VALUE, _SLOPE)[:, _FIELD.order]]) / 3456)
# From the coarser depth: values at the nodes -1 .. 8, vectors at the cells
# -2 .. 8 around a brick. The coarse nodes stay in the order of the grid: all
# the bricks around a node which is in none of them add the same numbers in the
# same order, and get the same bits. Else the surface could have cracks there.
PROLONG = sps.csr_array(_product(*3 * [_filter(
    _NODES_AROUND, range(-1, 5), _HAT, 2)])[_FUNCTION.order])
REFINE = sps.block_diag(3 * [sps.csr_array(_product(*3 * [_filter(
    _CELLS_AROUND, range(-2, 5), _QUADRATIC, 2)])[_FIELD.order])],
    format="csr")
# to the coarser depth: the hats of its nodes 0 .. 4, from the ones of a brick
RESTRICT = sps.csr_array(_product(*3 * [_filter(_OWN, range(5), _HAT, 2).T]))

# the sum over a cell and the ones next to it, and over the cells around a node
_NEARBY = sps.csr_array(_product(*3 * [_filter(
    _OWN, _NODES_AROUND, {-1: 1, 0: 1, 1: 1})])[:, _FUNCTION.order])
_TOUCHING = sps.csr_array(_product(*3 * [_filter(
    _OWN, _NODES_AROUND, {0: 1, 1: 1})])[:, _FUNCTION.order])


class Bricks:
    """The ``n`` bricks of a depth, whose grid has ``res`` cells along an axis.

    ``ijk`` ``(n, 3)``: their places in the grid of the bricks, and ``keys``:
    the same as sorted integers. ``neighbours`` ``(27, n)``: the numbers of the
    bricks at the ``OFFSETS`` from every brick, ``n`` where there is none.
    ``divided``: the cells of the octree which are split, see :meth:`split`.
    """

    def __init__(
        self, depth: int, cells: np.ndarray | None, coarser: "Bricks | None",
        boundary: Boundary,
    ) -> None:
        """Take the bricks with corners of the cells within two cells of these.

        All the bricks when ``cells`` is None. ``coarser``: the bricks of the
        depth before (None for depth 0).
        """
        self.res, self.coarser = 1 << depth, coarser
        neumann = boundary == "neumann"
        # with the Dirichlet condition, the last nodes are zero: not needed
        last = self.res >> 3 if neumann else max(self.res - 1, 0) >> 3

        def near(b: slice) -> np.ndarray:
            # the corners of 6^3 nodes are in all the bricks which these reach
            corners = cells[b] + cube([-2, 3])[:, None]
            return np.unique(encode(np.clip(corners >> 3, 0, last)))

        self.keys = encode(cube(range(last + 1))) if cells is None else \
            np.unique(np.concatenate(in_blocks(near, len(cells), 1 << 12)))
        if neumann:   # and the ones across the border, for the images
            for edge, step in ((last - 1, 1), (0, -1)):
                ijk = _decode(self.keys)
                self.keys = np.unique(encode(
                    ijk + step * (ijk == edge) * CORNERS[:, None]))
        self.n = len(self.keys)
        self.ijk = _decode(self.keys)
        self.neighbours = self.number(self.ijk + OFFSETS[:, None])
        if coarser is not None:
            # the brick which holds it, and in which of its 8 octants: a number
            # in CORNERS
            self.parent = coarser.number(self.ijk >> 1)
            self.octant = (self.ijk & 1) @ np.array([4, 2, 1])

        # The bricks at the border of the domain, or outside. The hat functions
        # of these ``partial`` nodes have only a ``share`` in the domain.
        self.border = np.flatnonzero(np.any(
            (self.ijk <= 0) | (self.ijk >= (self.res >> 3) - 1), axis=1))
        nodes = cube(range(SIDE))[:, None] + SIDE * self.ijk[self.border]
        nearest = np.clip(nodes, 0, self.res)
        outside = np.any(nodes != nearest, axis=2)
        ends = np.sum((nodes == 0) | (nodes == self.res), axis=2)
        share = np.where(outside, 0, (0.5 if neumann else 0.0) ** ends)
        self.partial = self.place(nodes[share < 1])
        self.share = share[share < 1].astype(np.float32)
        outside &= neumann   # else, zero on the border and outside
        self.outside = self.place(nodes[outside])
        self.nearest = self.place(nearest[outside])
        self.image = self.place(
            np.clip(2 * nearest - nodes, 0, self.res)[outside])

    def number(self, ijk: np.ndarray) -> np.ndarray:
        """Numbers of the bricks at ``ijk``, ``n`` where there is none."""
        keys = encode(ijk)
        i = np.minimum(np.searchsorted(self.keys, keys), self.n - 1)
        return np.where(self.keys[i] == keys, i, self.n)

    def _reach(self, marks: np.ndarray, matrix: sps.csr_array) -> np.ndarray:
        """Mark all which the ``matrix`` reaches from the ``marks``: ones."""
        out = self.zeros()

        def block(b: slice) -> None:
            out[:, b] = matrix @ self.around(marks, b) > 0
        in_blocks(block, self.n)
        return out

    def _near(self, cells: np.ndarray) -> np.ndarray:
        """Mark these cells and the ones next to them."""
        marks = self.zeros()
        marks.reshape(-1)[self.place(cells)] = 1
        return self._reach(marks, _NEARBY)

    def split(self, cells: np.ndarray) -> None:
        """Split these cells of the octree, and the ones next to them."""
        self.divided = self._near(cells) > 0

    def active(self, cells: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Mark the cells within two cells of these, and their corners.

        Returns ones and zeros for all the cells, and for all the nodes.
        """
        region = self._reach(self._near(cells), _NEARBY)
        return region, self._reach(region, _TOUCHING)

    def is_split(self, cells: np.ndarray) -> np.ndarray:
        """Whether these cells are split: the next depth has their children."""
        return self.divided.reshape(-1)[self.place(cells)]

    def place(
        self, nodes: np.ndarray, brick: np.ndarray | None = None,
    ) -> np.ndarray:
        """Places of ``nodes`` in a flat array of the depth.

        ``nodes`` ``(..., 3)`` are counted from the first node of a ``brick``
        which has them, or is beside the one which does; from the first node of
        the grid when it is not given.
        """
        beside, node = _locate(nodes)
        column = self.number(nodes >> 3) if brick is None else \
            self.neighbours[beside, brick]
        return node * (self.n + 1) + column

    def zeros(self) -> np.ndarray:
        """Values at the nodes of the depth."""
        return np.zeros((NODES, self.n + 1), dtype=np.float32)

    def around(self, values: np.ndarray, block: slice) -> np.ndarray:
        """Take the ``values`` around a ``block`` of the bricks.

        At the nodes -1 .. 8, or, for vectors, at the cells -2 .. 8: first the
        ones of the brick, then the others.
        """
        kind = _FUNCTION if len(values) == NODES else _FIELD
        beside, node = kind.others
        own = values.reshape(kind.parts, NODES, -1)[..., block]
        others = values.reshape(kind.parts, -1).take(
            node[:, None] * (self.n + 1) +
            self.neighbours[:, block][beside], axis=1)
        return np.concatenate([own, others], axis=1).reshape(
            -1, own.shape[-1])

    def under(self, values: np.ndarray, block: slice) -> np.ndarray:
        """Take the values of the coarser depth for a ``block`` of the bricks.

        ``values``: the ones around the bricks of the coarser depth, as the
        results of :meth:`around`.
        """
        kind = _FUNCTION if len(values) == AROUND else _FIELD
        index = kind.under[:, self.octant[block]] * values.shape[1] + \
            self.parent[block]
        return values.reshape(kind.parts, -1).take(index, axis=1).reshape(
            -1, index.shape[1])

    def prolong(self, values: np.ndarray) -> np.ndarray:
        """Values around the bricks of a function of the coarser depth.

        Given by its ``values`` around the bricks of that depth.
        """
        return np.concatenate(in_blocks(
            lambda b: PROLONG @ self.under(values, b), self.n), axis=1)

    def restrict(self, values: np.ndarray) -> np.ndarray:
        """Integrals against the hats of the coarser depth.

        From the ones against the hats of this depth: a coarse hat is a sum of
        finer ones.
        """
        places = self.coarser.place(
            cube(range(5))[:, None] + 4 * CORNERS[self.octant], self.parent)
        out = np.bincount(
            places.ravel(), (RESTRICT @ values[:, :-1]).ravel(),
            NODES * (self.coarser.n + 1)).astype(np.float32).reshape(NODES, -1)
        out[:, -1] = 0
        return out

    def exchange(self, values: np.ndarray) -> None:
        """Copy the own ``values`` of every brick to the bricks around it.

        ``values``: the ones around the bricks. At the nodes which are in no
        brick they are kept.
        """
        own = self.zeros()
        own[:, :-1] = values[:NODES]

        def block(b: slice) -> None:
            there = self.neighbours[:, b][_FUNCTION.others[0]] < self.n
            np.copyto(values[NODES:, b], self.around(own, b)[NODES:],
                      where=there)
        in_blocks(block, self.n)

    @cached_property
    def beyond(self) -> np.ndarray:
        """Places of the cells around the bricks which are outside."""
        cells = _FIELD.nodes[:, None] + SIDE * self.ijk[self.border]
        place, brick = np.nonzero(np.any(
            (cells < 0) | (cells >= self.res), axis=2))
        return place * self.n + self.border[brick]

    def cut(self, values: np.ndarray) -> None:
        """Multiply the values at the border with the share of the domain."""
        values.reshape(-1)[self.partial] *= self.share

    def mirror(self, values: np.ndarray) -> None:
        """Continue a function outside the domain, as its mirror image."""
        flat = values.reshape(-1)
        flat[self.outside] = flat[self.image]

    def fold(self, values: np.ndarray) -> None:
        """Add the values outside the domain to the nearest nodes on it.

        So the hats on the border continue outside as constants, where the
        splines of the border cells reach: the sum of all the hats stays 1.
        """
        flat = values.reshape(-1)
        np.add.at(flat, self.nearest, flat[self.outside])
        flat[self.outside] = 0
