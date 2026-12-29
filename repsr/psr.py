# Copyright (c) 2024-2026 Amin Darabi
# SPDX-License-Identifier: BSD-2-Clause
#
# This project started as a course project (IFT6113, Université de Montréal,
# Fall 2024) and has been developed further since then.
"""Screened Poisson Surface Reconstruction in pure NumPy / SciPy.

A compact re-implementation of Screened Poisson Surface Reconstruction
(Kazhdan & Hoppe, 2013), written to be read and compared against the
official C++ implementation (PoissonRecon, used through Open3D), whose
discretisation it follows (first-order elements):

    E_d(chi) = int |grad chi - V|^2
               + alpha * spn * Area / N * 2^d * sum_{cells c of depth d}
                                            W_c (chi(p_c) - 1/2)^2

for every depth ``d`` in turn, where ``chi`` is the sum of the depths up to
``d`` and only the part of depth ``d`` is unknown.

* ``chi`` is the indicator function: it rises by about ``spn`` across the
  surface, around 1/2; ``V`` is ``spn`` times the inward normal field. Every
  sample is splatted with quadratic B-splines (as PoissonRecon,
  ``NORMAL_DEGREE = 2``) at the depth where an octree cell holds about
  ``samples_per_node`` samples (``spn``), interpolating between the two
  nearest depths; the octree is not refined beyond that depth.
* ``chi`` is represented in a *hierarchical* basis: the sum, over octree
  depths, of trilinear (first-order B-spline) hat functions on the grid of
  spacing ``2^-d``. Depths ``<= full_depth`` are complete grids; finer depths
  only have the nodes near the samples (adaptive). The grids are stored in
  bricks of 8^3 nodes (see :mod:`repsr.bricks`).
* Screening: at depth ``d`` the samples are gathered per cell ``c`` (their
  centroid ``p_c`` and total weight ``W_c``) and weighted by ``2^d``, as in
  PoissonRecon.
* Like PoissonRecon's cascadic multigrid, the depths are solved coarse to
  fine; each depth solves (with conjugate gradients) for the correction left
  over by the coarser depths.
* The iso-value is the weighted average of ``chi`` at the samples, and the
  surface is extracted on the leaves of the octree, without cracks between
  leaves of different depths (as in PoissonRecon, surfaces far from the
  samples are extracted too).

The SciPy KD-tree gives the sampling density (the area ``Area/N`` covered by
each sample, from its nearest neighbours), from which the splatting depths
are derived, and the per-vertex density returned along with the mesh. The
stiffness matrix of a depth is not stored: the values around all its bricks are
multiplied with the same small matrix. A node only has its diagonal and its
last solution. What depends on the samples is stored as sparse matrices: their
splats (27 entries per sample and depth), the screening and the interpolation
(8 entries). The solver works in single precision, as PoissonRecon; the points
are in double precision, which large coordinates, e.g. the ones of a map, need.

Known differences from the C++ code: the density comes from k-NN instead of
a splatted kernel density, linear systems are solved by conjugate gradients
instead of Gauss-Seidel, the active nodes are those within two cells of the
samples, the vertices are interpolated linearly (as with its option
``--linearFit``), and the boundary condition is Dirichlet by default (as iPSR;
Neumann in PoissonRecon and Open3D).

Example:
-------
>>> from repsr.psr import poisson_reconstruction
>>> vertices, triangles, densities = poisson_reconstruction(
...     points, normals, depth=8, point_weight=10.0)

"""

import argparse
import sys
from collections.abc import Callable
from functools import partial
from typing import NamedTuple

import numpy as np
import scipy.sparse as sps
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

from repsr._solver import _SolverCLI
from repsr.bricks import (
    AROUND,
    CORNERS,
    DIVERGENCE,
    NODES,
    OFFSETS,
    REFINE,
    SIDE,
    STIFFNESS,
    Bricks,
    cube,
    encode,
    in_blocks,
    place_around,
)
from repsr.utility import LARGEST, Boundary, normals_point_inward

# ---- Points and the functions of a grid ----

def _cells(x: np.ndarray, res: int) -> np.ndarray:
    """Cells of the grid ``res`` which hold the points ``x``."""
    return np.clip(np.floor(x * res).astype(np.int64), 0, res - 1)


def _morton(cells: np.ndarray, depth: int) -> np.ndarray:
    """Keys which sort ``cells`` along a Morton curve.

    The bits of the three coordinates in turn: without its last three bits,
    the key of a cell is the one of its parent.
    """
    return sum((((cells >> bit & 1) @ np.array([4, 2, 1])) << 3 * bit
                for bit in range(depth)), np.zeros(len(cells), np.int64))


def _rows(places: np.ndarray, values: np.ndarray, size: int) -> sps.csr_array:
    """Sparse matrix with the same number of entries in every row.

    ``places`` and ``values``: their columns (below ``size``) and values.
    """
    # smaller integers are faster, where they are enough
    kind = np.int32 if max(size, places.size) < 1 << 31 else np.int64
    first = np.arange(0, places.size + 1, places.shape[1], dtype=kind)
    return sps.csr_array(
        (values.astype(np.float32).ravel(), places.astype(kind).ravel(),
         first), shape=(len(places), size))


def _hats(
    bricks: Bricks, x: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Hat functions of a depth which are not zero at the points ``x``.

    Returns the brick of every point, the 8 corners of its cell, counted from
    the first node of the brick, and the values of their hats at the point. A
    point which is in no brick gets one which has a corner of the cell, the
    number ``bricks.n`` when there is none.
    """
    cell = _cells(x, bricks.res)
    brick = bricks.number(cell >> 3)
    left = np.flatnonzero(brick == bricks.n)
    brick[left] = bricks.number((cell[left, None] + CORNERS) >> 3).min(1)
    first = SIDE * bricks.ijk.take(brick, axis=0, mode="clip")
    f = x * bricks.res - cell
    w = np.stack([1 - f, f], -1)
    values = (w[:, 0, CORNERS[:, 0]] * w[:, 1, CORNERS[:, 1]] *
              w[:, 2, CORNERS[:, 2]])
    return brick, (cell - first)[:, None] + CORNERS, values


def _interpolation(
    bricks: Bricks, brick: np.ndarray, nodes: np.ndarray, values: np.ndarray,
) -> sps.csr_array:
    """Matrix which gives the values of a function at some points.

    From its values at the nodes -1 .. 8 around the bricks. The points are
    given by the results of :func:`_hats`.
    """
    return _rows(place_around(nodes) * bricks.n + brick[:, None], values,
                 AROUND * bricks.n)


def _splats(
    bricks: Bricks, x: np.ndarray, weights: np.ndarray,
) -> sps.csc_array:
    """Matrix (cells x points) which splats values at ``x`` on the cells.

    With the quadratic B-splines of the cells, normalised to a unit integral,
    times the ``weights`` of the points.
    """
    res = bricks.res

    def block(b: slice) -> tuple[np.ndarray, np.ndarray]:
        cell = _cells(x[b], res)
        t = x[b] * res - cell - 0.5
        w = np.stack([0.5 * (0.5 - t) ** 2, 0.75 - t ** 2,
                      0.5 * (0.5 + t) ** 2], -1)
        w[..., 0][cell == 0] = 0         # nothing outside the domain
        w[..., 2][cell == res - 1] = 0
        i, j, k = OFFSETS.T + 1
        values = (w[:, 0, i] * w[:, 1, j] * w[:, 2, k] *
                  (weights[b] * res ** 3)[:, None])
        return bricks.place((cell & 7)[:, None] + OFFSETS,
                            bricks.number(cell >> 3)[:, None]), values

    places, values = (
        np.concatenate(a) for a in
        zip(*in_blocks(block, len(x), 1 << 11), strict=True))
    return _rows(places, values, NODES * (bricks.n + 1)).T


# ---- The linear system of a depth ----

def _dot(a: np.ndarray, b: np.ndarray) -> float:
    """Dot product: of every row, then their sum in double precision."""
    return float(np.einsum("ij,ij->i", a, b).sum(dtype=np.float64))


class _System:
    """The linear system of one depth, and its last solution ``x``.

    ``(K + S^T S) x = <grad phi, V - grad chi> + S^T w (1/2 - chi)``

    with the hats ``phi`` of the depth, the solution ``chi`` of the coarser
    depths, the stiffness matrix K (``stiffness``, for every brick), and the
    screening at the ``points`` (cell centroids): ``w`` are the roots of their
    ``weights``, and ``S = w phi`` (``screen``). Only the right-hand side
    depends on the normals, through V and ``chi``.
    ``free``: 0 at the nodes which are too far from the samples to be unknowns,
    1 at the others (None: a complete grid, no node is too far).
    """

    def __init__(
        self, bricks: Bricks, points: np.ndarray, weights: np.ndarray,
        free: np.ndarray | None,
    ) -> None:
        self.bricks = bricks
        # h = 1 / res is the spacing: h^3 (volume) / h^2 (two derivatives)
        self.stiffness = STIFFNESS * np.float32(1 / bricks.res)

        # ``screen`` has only the nodes which it reaches: it is faster
        brick, nodes, values = _hats(bricks, points)
        places = bricks.place(nodes, brick[:, None])
        reached = np.zeros(NODES * (bricks.n + 1), dtype=bool)
        reached[places] = True
        self.reached = np.flatnonzero(reached)
        self.root_weights = np.sqrt(weights).astype(np.float32)
        self.screen = _rows(
            np.cumsum(reached, dtype=np.int32)[places] - 1,
            self.root_weights[:, None] * values, len(self.reached))
        self.interpolation = _interpolation(bricks, brick, nodes, values)

        # Infinity, for a zero in ``r / diagonal``, at the nodes which are no
        # unknowns: where ``free`` is 0, on the border (Dirichlet), outside the
        # domain (there, ``mirror`` puts the images) or in no brick.
        diagonal = bricks.zeros() + self.stiffness.diagonal()[:, None]
        bricks.cut(diagonal)
        if free is not None:
            diagonal *= free
        diagonal[diagonal == 0] = diagonal[:, -1] = np.inf
        diagonal.reshape(-1)[self.reached] += np.bincount(
            self.screen.indices, self.screen.data ** 2, len(self.reached))
        self.diagonal = diagonal
        self.x = bricks.zeros()

    def _stiff(
        self, around: Callable[[slice], np.ndarray], out: np.ndarray,
    ) -> None:
        """Stiffness matrix times a function, given ``around`` the bricks."""
        def block(b: slice) -> None:
            out[:, b] = self.stiffness @ around(b)
        in_blocks(block, self.bricks.n)
        self.bricks.cut(out)

    def product(self, p: np.ndarray, out: np.ndarray) -> None:
        """Matrix of the system times ``p``, which gets its mirror images."""
        self.bricks.mirror(p)
        self._stiff(partial(self.bricks.around, p), out)
        out.reshape(-1)[self.reached] += self.screen.T @ (
            self.screen @ p.reshape(-1)[self.reached])

    def solve(
        self, r: np.ndarray, chi: np.ndarray, cg_tol: float, cg_iters: int,
    ) -> None:
        """Solve with conjugate gradients, from the last solution.

        ``r``: ``<grad phi, V>`` at the nodes (it is overwritten); ``chi``: the
        solution of the coarser depths, around the bricks. The one of this
        depth is added to it.
        """
        x, q, diagonal = self.x, self.bricks.zeros(), self.diagonal
        self._stiff(lambda b: chi[:, b], q)   # <grad phi, grad chi>
        r -= q
        r.reshape(-1)[self.reached] += self.screen.T @ (self.root_weights * (
            0.5 - self.interpolation @ chi.reshape(-1)))
        # the tolerance is relative to the right-hand side (x = 0)
        p = r / diagonal
        # numbers of single precision do not get much closer
        smallest = max(cg_tol, 1e-5) ** 2 * _dot(r, p)
        if x.any():
            self.product(x, q)
            r -= q
            p = r / diagonal

        z = np.empty_like(r)   # also for the products: new arrays are slower
        error = _dot(r, p)
        for _ in range(cg_iters):
            if error <= smallest:
                break
            self.product(p, q)   # p, and so x, get their mirror images
            curvature = _dot(p, q)
            if curvature <= 0:   # the numbers are too small
                break
            step = error / curvature
            x += np.multiply(step, p, out=z)
            r -= np.multiply(step, q, out=z)
            np.divide(r, diagonal, out=z)
            last, error = error, _dot(r, z)
            p *= error / last
            p += z

        def add(b: slice) -> None:
            chi[:, b] += self.bricks.around(x, b)
        in_blocks(add, self.bricks.n)


# ---- The surface ----

class _Leaves(NamedTuple):
    """Leaves of an octree where a function has a change of sign.

    The finest ones first. Their lower corners and sizes are the ones on the
    finest grid. ``values``: the function at their 8 corners (positive inside,
    one value per corner whatever the leaf).
    """

    lower: np.ndarray
    size: np.ndarray
    values: np.ndarray


def _crossings(
    leaves: _Leaves, find: Callable[[np.ndarray], np.ndarray], axis: int,
) -> tuple[np.ndarray, dict[int, list[tuple[np.ndarray, ...]]]]:
    """Edges along an ``axis`` where the function changes its sign.

    Returns the vertices on them, on the finest grid, and for the four faces
    around every edge, by their normals: the lower corner of the face (a key),
    the place of the vertex on its border, whether the border enters the inside
    there, and the vertex in the loops of the leaves below and above the face.
    See :func:`_surface`.
    """
    lower, size, values = leaves
    # The edges: lower end, length, values. Each one once, from the finest leaf
    # which has it.
    low = np.flatnonzero(CORNERS[:, axis] == 0)
    high = low + (4 >> axis)
    leaf, edge = np.nonzero((values[:, low] > 0) != (values[:, high] > 0))
    start = lower[leaf] + CORNERS[low[edge]] * size[leaf, None]
    _, first = np.unique(encode(start), return_index=True)
    leaf, edge, start = leaf[first], edge[first], start[first]
    length = size[leaf]
    va, vb = (values[leaf, end[edge]].astype(np.float64)
              for end in (low, high))

    # The four leaves around it, below and above along the axes b and c. An
    # edge longer than one of them is not an edge of the octree: its parts are.
    b, c = (axis + 1) % 3, (axis + 2) % 3
    shift = np.zeros((4, 3), dtype=np.int64)
    shift[:2, b] = shift[::2, c] = -1
    cells = start[:, None] + shift
    sizes = find(cells)
    whole = np.all((sizes == 0) | (sizes >= length[:, None]), axis=1)
    start, length, va, vb, cells, sizes = (
        a[whole] for a in (start, length, va, vb, cells, sizes))
    vertices = start.astype(np.float64)
    vertices[:, axis] += length * va / (va - vb)

    # The vertex in the loops of these leaves. A leaf which fills two of the
    # quadrants around the edge has the place of the first one.
    around = encode(cells & -sizes[..., None])
    place = 4 * np.arange(len(start), dtype=np.int64)[:, None] + np.arange(4)
    for q, other in ((1, 0), (2, 0), (3, 2), (3, 1)):
        same = around[:, q] == around[:, other]
        place[same, q] = place[same, other]
    place[sizes == 0] = -1 << 60   # outside the domain: always negative

    # The four faces. Seen from above, the edge is the bottom, right, top or
    # left side of the face: its place on the border, counterclockwise from the
    # lower left corner.
    faces = {b: [], c: []}
    for normal, below, above, begin, sign in (
            (c, 2, 3, 0, 1), (b, 0, 2, 1, 1), (c, 0, 1, 3, -1),
            (b, 1, 3, 4, -1)):
        use = place[:, below] != place[:, above]   # else, the same leaf
        s = sizes[use][:, [below, above]]
        s = np.where(s.min(1) > 0, s.min(1), s.max(1))
        lowest = cells[use, above] & -s[:, None]   # s is a power of two
        faces[normal].append((
            encode(lowest),
            begin * s + sign * (start[use, axis] - lowest[:, axis]),
            (va[use] <= 0) == (sign > 0),
            place[use, below], place[use, above]))
    return vertices, faces


def _surface(
    leaves: _Leaves, find: Callable[[np.ndarray], np.ndarray],
) -> tuple[np.ndarray, np.ndarray]:
    """Zero set of a function given at the corners of the leaves of an octree.

    Without cracks between leaves of different depths (as PoissonRecon; Kazhdan
    et al., "Unconstrained Isosurface Extraction on Arbitrary Octrees", 2007).
    ``find`` gives the size of the leaves which hold some cells of the finest
    grid, 0 outside the domain.

    * A vertex on every edge with a change of sign. Where leaves of several
      depths meet, the edges are the ones of the finest.
    * Segments on every face between two leaves (the one of the finer leaf):
      going round its border, from each vertex where it enters the inside to
      the next one, where it leaves it. Both leaves get the same segments,
      whatever their depths: there are no cracks.
    * The segments of a leaf form closed loops, filled by :func:`_fill`.

    Returns the vertices, on the finest grid, and the links of the loops. The
    place ``4 v + q`` stands for the vertex ``v`` in the loop of the leaf in
    the quadrant ``q`` around its edge; its link is the next place of the loop
    (itself: in no loop).
    """
    # the edges along x, y and z, in a thread each
    vertices, faces = zip(*in_blocks(
        lambda s: _crossings(leaves, find, s.start), 3, 1), strict=True)
    first = np.cumsum([0, *(len(v) for v in vertices)])
    links = np.arange(4 * first[-1])

    def connect(normal: slice) -> None:
        """Take the segments on the faces with a normal along this axis."""
        parts = [
            (*on_face, below + 4 * number, above + 4 * number)
            for number, tables in zip(first[:-1], faces, strict=True)
            for *on_face, below, above in tables.get(normal.start, ())]
        face, along, enters, below, above = map(
            np.concatenate, zip(*parts, strict=True))
        order = np.lexsort((along, face))
        face, enters, below, above = (
            a[order] for a in (face, enters, below, above))
        # from the vertices where the border enters the inside to the next ones
        start = np.flatnonzero(np.diff(face, prepend=-1))
        following = np.arange(1, len(face) + 1)
        following[np.append(start, len(face))[1:] - 1] = start
        enters = np.flatnonzero(enters)
        following = following[enters]
        # outward for the leaf below the face, reversed for the one above
        for u, v in ((below[enters], below[following]),
                     (above[following], above[enters])):
            links[u[u >= 0]] = v[u >= 0]
    in_blocks(connect, 3, 1)
    return np.concatenate(vertices), links


def _fill(
    vertices: np.ndarray, links: np.ndarray, *, fewer_triangles: bool,
) -> tuple[np.ndarray, np.ndarray]:
    """Fill the loops of :func:`_surface` with triangles.

    Around the centre of a loop, a new vertex. With ``fewer_triangles``, about
    half as many: from the vertex which is the nearest to the centre. Except
    where a diagonal of the loop would lie in a face of the leaf: the leaf on
    the other side of it could have the same diagonal, and this edge would have
    four triangles. Returns all the vertices, and the triangles.
    """
    loop = connected_components(
        _rows(links[:, None], np.ones(len(links)), len(links)),
        connection="strong")[1]
    # Two segments go along an edge and back: nothing to fill. Around the
    # centre, three give three triangles and not one: every face votes in the
    # normal update of iPSR, and with fewer, larger faces it converged later on
    # noisy points.
    smallest = 3
    kept = np.bincount(loop) >= smallest
    place = np.flatnonzero(kept[loop])
    loop = (np.cumsum(kept) - 1)[loop[place]]
    u, v = place // 4, links[place] // 4
    x = vertices[u]
    centre = np.stack([np.bincount(loop, x[:, i]) for i in range(3)], 1) / \
        np.bincount(loop)[:, None]
    if not fewer_triangles:
        return np.concatenate([vertices, centre]), \
            np.stack([u, v, len(vertices) + loop], 1)

    distance = np.linalg.norm(x - centre[loop], axis=1)
    least = np.full(len(centre), np.inf)
    np.minimum.at(least, loop, distance)
    nearest = np.zeros(len(centre), dtype=np.int64)
    at = np.flatnonzero(distance == least[loop])
    nearest[loop[at]] = at
    start, second = u[nearest][loop], v[nearest][loop]
    # a triangle for every segment which does not touch the start; the
    # diagonals are the sides of these triangles which are not in the loop
    kept = (u != start) & (v != start)
    flat = np.flatnonzero(kept & (u != second))
    flat = flat[np.any(x[flat] == vertices[start[flat]], axis=1)]
    around = np.zeros(len(centre), dtype=bool)
    around[loop[flat]] = True
    number = len(vertices) + np.cumsum(around) - 1
    third = np.where(around[loop], number[loop], start)
    kept |= around[loop]
    return np.concatenate([vertices, centre[around]]), \
        np.stack([a[kept] for a in (u, v, third)], 1)


# ---- The reconstruction ----

def _to_cube(
    points: np.ndarray, scale: float,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Map the points into the unit cube.

    Returns them, and the lowest corner and the side of the cube around them:
    ``scale`` times as wide as their bounding box.
    """
    if not scale >= 1:   # some points would be outside
        error_message = f"scale below 1: {scale}"
        raise ValueError(error_message)
    low, high = points.min(0), points.max(0)
    size = (high - low).max() * scale
    if not 0 < size < LARGEST:
        error_message = \
            f"points at one place, too far apart or not finite: {size}"
        raise ValueError(error_message)
    origin = (low + high) / 2 - size / 2
    return (points - origin) / size, origin, size


class _Problem:
    """The reconstruction of some points, for any normals.

    Everything of :func:`poisson_reconstruction` which depends only on the
    positions of the points: the samples and their density, the octree, and the
    linear systems of all the depths.
    """

    # the options of poisson_reconstruction
    def __init__(  # noqa: PLR0913
        self, points: np.ndarray, *, depth: int, full_depth: int,
        samples_per_node: float, point_weight: float, scale: float,
        k_area: int, boundary: Boundary,
    ) -> None:
        if boundary not in ("neumann", "dirichlet"):
            error_message = f"Unknown boundary: {boundary}"
            raise ValueError(error_message)
        if depth < 0:
            error_message = f"depth below 0: {depth}"
            raise ValueError(error_message)

        x, self.origin, self.size = _to_cube(points, scale)

        # In the order of the keys, the points in a cell of any depth follow
        # each other. The copies of a point (in a cell of depth 20) count once.
        key = _morton(_cells(x, 1 << 20), 20)
        self.order = np.argsort(key, kind="stable")
        key = key[self.order]
        first = np.flatnonzero(np.diff(key, prepend=-1))
        x, key = x[self.order[first]], key[first]

        # Area of each point from its k nearest neighbours (sampling density).
        self.tree, self.k = cKDTree(x), min(k_area, len(x) - 1)
        area = np.pi / self.k * self.tree.query(
            x, [self.k + 1], workers=-1)[0][:, 0] ** 2 \
            if self.k > 0 else np.ones(len(x))

        # Merge the points falling in the same finest cell (as PoissonRecon).
        depth = min(depth, 20)   # there are no keys for deeper cells
        key >>= 3 * (20 - depth)
        start = np.flatnonzero(np.diff(key, prepend=-1))
        key, self.start = key[start], first[start]
        self.group = np.empty(len(points), dtype=np.int64)
        self.group[self.order] = np.repeat(
            np.arange(len(start)), np.diff(self.start, append=len(points)))
        self.count = np.diff(start, append=len(x)).astype(np.float64)
        self.samples = np.add.reduceat(x, start) / self.count[:, None]
        # times samples_per_node: ``area / count`` is the area of a cell which
        # holds that many points
        self.area = samples_per_node * np.add.reduceat(area, start)

        # Splatting depth: where a cell holds samples_per_node samples, split
        # between the two nearest depths; no refinement beyond it.
        level = np.clip(-np.log(np.maximum(self.area / self.count, 1e-99)) /
                        np.log(4), 0, depth)
        top = np.ceil(level).astype(np.int64)
        part = 1 - (top - level)
        self.finest = max(int(top.max()), 1)
        self.full_depth = min(max(full_depth, 1), self.finest)

        screen = point_weight * samples_per_node * area.mean()
        self.bricks, self.splats, self.systems = [], [], []
        for d in range(self.finest + 1):
            # the cells with samples which refine to this depth (None: a
            # complete grid)
            cells = None if d <= self.full_depth else \
                _cells(self.samples[top >= d], 1 << d)
            bricks = Bricks(
                d, cells, self.bricks[-1] if d else None, boundary)
            index = np.flatnonzero((top == d) | (top == d + 1))
            self.splats.append((index, _splats(
                bricks, self.samples[index],
                np.where(top == d, part, 1 - part)[index])))
            centroid, weight = self._gather(key >> 3 * (depth - d))
            free = None
            if cells is not None:
                region, free = bricks.active(cells)
                held = region.reshape(-1)[
                    bricks.place(_cells(centroid, bricks.res))] > 0
                centroid, weight = centroid[held], weight[held]
            self.systems.append(_System(
                bricks, centroid, screen * bricks.res * weight, free))
            self.bricks.append(bricks)
            # the octree: the next depth has the cells near its samples
            if self.full_depth <= d < self.finest:
                bricks.split(_cells(self.samples[top > d], bricks.res))

        # Every sample gets the value of the finest depth which reaches it.
        self.at_samples, left = [], np.arange(len(self.samples))
        for d in range(self.finest, -1, -1):
            bricks = self.bricks[d]
            brick, *hats = _hats(bricks, self.samples[left])
            held = brick < bricks.n
            self.at_samples.append((left[held], _interpolation(
                bricks, brick[held], *(a[held] for a in hats))))
            left = left[~held]

    def sums(self, values: np.ndarray) -> np.ndarray:
        """Sum the ``values`` of the points of every sample."""
        return np.add.reduceat(values[self.order], self.start)

    def _gather(self, key: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Centroids and total weights of the samples with the same ``key``."""
        start = np.flatnonzero(np.diff(key, prepend=-1))
        weight = np.add.reduceat(self.count, start)
        total = np.add.reduceat(self.count[:, None] * self.samples, start)
        return total / weight[:, None], weight

    def _divergence(
        self, d: int, inward: np.ndarray, coarser: np.ndarray | None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
        """``<grad phi, V>`` at the nodes of a depth, without the finer splats.

        ``coarser``: the normal field up to the depth before, at the cells
        -2 .. 8 around its bricks. Returns the part of the splats of the depth
        alone, the one with the coarser splats too, and the field for the next
        depth (None after the finest).
        """
        bricks, (index, matrix) = self.bricks[d], self.splats[d]
        # x, y and z, in a thread each
        splats = np.concatenate(in_blocks(
            lambda a: matrix @ inward[index, a.start].astype(np.float32),
            3, 1)).reshape(3 * NODES, -1)
        # h = 1 / res is the spacing: h^3 (volume) / h (one derivative)
        divergence = DIVERGENCE * np.float32(1 / bricks.res ** 2)
        own, whole = bricks.zeros(), bricks.zeros()
        field = None if d == self.finest else np.empty(
            (DIVERGENCE.shape[1], bricks.n), dtype=np.float32)

        def block(b: slice) -> None:
            v = bricks.around(splats, b)
            own[:, b] = divergence @ v
            if coarser is not None:
                v += REFINE @ bricks.under(coarser, b)
            whole[:, b] = divergence @ v
            if field is not None:
                field[:, b] = v
        in_blocks(block, bricks.n, 64)
        if field is not None:   # no splines of cells outside the domain
            field.reshape(3, -1)[:, bricks.beyond] = 0
        return own, whole, field

    def right_hand_sides(self, inward: np.ndarray) -> list[np.ndarray]:
        """``<grad phi, V>`` at the nodes of every depth.

        The normal field is the sum of the quadratic splats of every depth: the
        ``inward`` normals (times the areas) of the samples, split between the
        two depths around their splatting depth. The right-hand side of depth d
        has the projection of the splats of the coarser depths (refined depth
        by depth) and of the finer ones (restricted depth by depth). Both are
        exact, except at the border: the splats have no splines of cells
        outside the domain, and the refined ones are dropped before the next
        depth.
        """
        own, whole, field = [], [], None
        for d in range(self.finest + 1):
            part, total, field = self._divergence(d, inward, field)
            own.append(part)
            whole.append(total)
        finer = 0
        for d in range(self.finest, 0, -1):
            finer = self.bricks[d].restrict(own.pop() + finer)
            whole[d - 1] += finer
        for bricks, values in zip(self.bricks, whole, strict=True):
            bricks.fold(values)
        return whole

    def solve(
        self, normals: np.ndarray, cg_tol: float, cg_iters: int,
    ) -> list[np.ndarray]:
        """Solve for the outward ``normals`` of the samples.

        Returns the indicator function: for every depth, the sum of the depths
        up to it at the nodes -1 .. 8 around its bricks. ``iso`` is its average
        at the samples. The surface is ``inside_out`` when the function is
        above it at the corners of the domain (Neumann boundary conditions
        leave the global sign of the normals free).
        """
        whole = self.right_hand_sides(-normals * self.area[:, None])
        totals = []
        for bricks, system, rhs in zip(
                self.bricks, self.systems, whole, strict=True):
            total = bricks.prolong(totals[-1]) if totals else \
                np.zeros((AROUND, bricks.n), dtype=np.float32)
            system.solve(rhs, total, cg_tol, cg_iters)
            totals.append(total)
        chi = np.empty(len(self.samples))
        for (index, matrix), total in zip(
                self.at_samples, reversed(totals), strict=True):
            chi[index] = matrix @ total.reshape(-1)
        self.iso = np.average(chi, weights=self.count)
        bricks, total = self.bricks[self.full_depth], totals[self.full_depth]
        corners = _interpolation(bricks, *_hats(
            bricks, CORNERS.astype(np.float64))) @ total.reshape(-1)
        self.inside_out = corners.mean() > self.iso
        return totals

    def _leaf_sizes(self, cells: np.ndarray) -> np.ndarray:
        """Size of the leaves of the octree which hold ``cells``.

        Both on the finest grid; 0 outside the domain.
        """
        sizes = np.zeros(cells.shape[:-1], dtype=np.int64)
        left = np.nonzero(np.all(
            (cells >= 0) & (cells < 1 << self.finest), axis=-1))
        cells = cells[left]
        for d in range(self.finest, self.full_depth, -1):
            held = self.bricks[d - 1].is_split(cells >> (self.finest - d + 1))
            sizes[tuple(i[held] for i in left)] = 1 << (self.finest - d)
            left, cells = tuple(i[~held] for i in left), cells[~held]
        sizes[left] = 1 << (self.finest - self.full_depth)
        return sizes

    def _crossed(
        self, d: int, total: np.ndarray, finer: np.ndarray | None,
    ) -> list[tuple[np.ndarray, np.ndarray, np.ndarray]]:
        """Leaves of a depth where the indicator function crosses zero.

        ``total``: the function around the bricks; at the nodes which it shares
        with the next depth it gets the values of that one, ``finer`` (None:
        it is the finest). Returns the arrays of :class:`_Leaves`, in parts.
        """
        bricks = self.bricks[d]
        if finer is not None:
            fine, shared = self.bricks[d + 1], cube(range(4))
            total[place_around(shared[:, None] + 4 * CORNERS[fine.octant]),
                  fine.parent] = finer[place_around(2 * shared)]
            bricks.exchange(total)
        corners = place_around(cube(range(9))).reshape(9, 9, 9)
        size = 1 << (self.finest - d)

        def block(b: slice) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
            # the number of the corners of every cell which are inside
            inside = (total[:, b] > 0).astype(np.int8)[corners]
            inside = inside[1:] + inside[:-1]
            inside = inside[:, 1:] + inside[:, :-1]
            inside = inside[:, :, 1:] + inside[:, :, :-1]
            *local, brick = np.nonzero(
                (inside > 0) & (inside < len(CORNERS)))
            local, brick = np.stack(local, -1), brick + b.start
            lower = (local + 8 * bricks.ijk[brick]) * size
            sizes = self._leaf_sizes(lower)
            kept = sizes == size
            return lower[kept], sizes[kept], total[
                place_around(local[kept, None] + CORNERS), brick[kept, None]]
        return in_blocks(block, bricks.n)

    def surface(
        self, totals: list[np.ndarray], *, fewer_triangles: bool,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Iso-surface of a solution, on the leaves of the octree.

        The depths which are used are taken out of the list ``totals``: less
        memory. Returns the vertices, in the unit cube, and the triangles.
        """
        parts, finer = [], None
        for d in range(self.finest, self.full_depth - 1, -1):
            total = totals.pop() - np.float32(self.iso)
            parts += self._crossed(d, total, finer)
            finer = total
        leaves = _Leaves(*map(np.concatenate, zip(*parts, strict=True)))
        vertices, triangles = _fill(*_surface(leaves, self._leaf_sizes),
                                    fewer_triangles=fewer_triangles)
        return vertices / (1 << self.finest), triangles


# every option of the method is a parameter, given by its name
def poisson_reconstruction(  # noqa: PLR0913
    points: np.ndarray,
    normals: np.ndarray,
    *,
    depth: int = 8,
    full_depth: int = 5,
    samples_per_node: float = 1.5,
    point_weight: float = 2.0,
    scale: float = 1.1,
    k_area: int = 16,
    cg_tol: float = 1e-3,
    cg_iters: int = 100,
    boundary: Boundary = "dirichlet",
    densities: bool = True,
    fewer_triangles: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    """Screened Poisson surface reconstruction of an oriented point cloud.

    Parameters
    ----------
    points : np.ndarray
        ``(n, 3)`` sample positions (copies of a point count once, but all
        their normals count in the mean normal of a cell)
    normals : np.ndarray
        ``(n, 3)`` outward normals (need not be unit length)
    depth : int, optional
        Maximum octree depth (grid of at most ``2^depth`` cells per axis), by
        default 8; more than 20 counts as 20. As in PoissonRecon, sparse
        regions stop refining earlier.
    full_depth : int, optional
        Depths up to this one are complete grids, by default 5
    samples_per_node : float, optional
        Number of samples per octree cell at the splatting depth, by default
        1.5 (as Open3D). With the "dirichlet" boundary not below 0.5: the
        function rises by about this number, from 0 outside, and has to pass
        1/2 at the points
    point_weight : float, optional
        Screening weight alpha, by default 2.0 (as Open3D / PoissonRecon
        with first-order elements; iPSR uses 10)
    scale : float, optional
        Ratio between the reconstruction cube and the bounding box, at least
        1, by default 1.1
    k_area : int, optional
        Neighbours used to estimate the area of each sample, by default 16
    cg_tol, cg_iters : float, int, optional
        Relative tolerance (at least 1e-5) and maximum iterations of the
        conjugate gradient solve of every depth, by default 1e-3 and 100
        (PoissonRecon also solves approximately, with 8 Gauss-Seidel sweeps
        per depth)
    boundary : {"dirichlet", "neumann"}, optional
        Boundary condition of the indicator function on the reconstruction
        cube, by default "dirichlet" (zero, as iPSR: the surface is closed, and
        outliers do much less harm; the normals must point outward, with inward
        ones a second surface appears along the cube); with "neumann" (as
        Open3D) its normal derivative is zero: the surface is open where it
        reaches the cube, for open surfaces which span the points, e.g. a
        terrain
    densities : bool, optional
        Compute the density at the vertices, by default True
    fewer_triangles : bool, optional
        Fill the polygons of the surface from one of their vertices, by default
        True. False fills them around their centre, with about twice as many
        triangles: for the loop of iPSR, where every triangle votes

    Returns
    -------
    tuple[np.ndarray, np.ndarray, np.ndarray | None]
        Vertices ``(v, 3)``, triangles ``(f, 3)`` with outward orientation
        (a closed surface, except where it leaves the reconstruction cube),
        and the octree depth where a cell holds ``samples_per_node`` samples,
        at every vertex (to trim low density regions, as Open3D's densities;
        None without ``densities``).

    Raises
    ------
    ValueError
        When there are not as many normals as points, when all the normals are
        zero or not finite, when a point is not finite, when all the points are
        at one place, when the ``depth`` is below 0 or the ``scale`` below 1,
        or when the ``boundary`` is unknown

    """
    points = np.asarray(points, dtype=np.float64)
    normals = np.asarray(normals, dtype=np.float64)
    if len(normals) != len(points):
        error_message = f"{len(points)} points, but {len(normals)} normals"
        raise ValueError(error_message)
    # a normal which is not finite counts as a null one: no direction
    normals = np.where(
        np.isfinite(normals).all(1, keepdims=True), normals, 0.0)
    if not normals.any():
        error_message = "all the normals are zero or not finite"
        raise ValueError(error_message)
    # only the directions count: the largest component of each becomes one,
    # the squares of very short or long ones would be zero or infinite
    largest = np.abs(normals).max(1, keepdims=True)
    normals = normals / np.where(largest > 0, largest, 1)

    problem = _Problem(
        points, depth=depth, full_depth=full_depth,
        samples_per_node=samples_per_node, point_weight=point_weight,
        scale=scale, k_area=k_area, boundary=boundary)
    normals = _unit(problem.sums(_unit(normals)))
    totals = problem.solve(normals, cg_tol, cg_iters)
    problem.systems = problem.splats = None   # less memory
    vertices, triangles = problem.surface(
        totals, fewer_triangles=fewer_triangles)
    density = None
    if densities:
        k = max(problem.k, 1)
        radius = problem.tree.query(vertices, [k], workers=-1)[0][:, 0]
        density = -np.log(samples_per_node * np.pi * radius ** 2 / k) / \
            np.log(4)
    return vertices * problem.size + problem.origin, triangles, density


def _unit(vectors: np.ndarray) -> np.ndarray:
    """Vectors of length one; zero for the very short ones: no direction."""
    length = np.linalg.norm(vectors, axis=1, keepdims=True)
    tiny = 1e-12
    return np.where(length > tiny, vectors / np.maximum(length, tiny), 0.0)


class PSR(_SolverCLI):
    """Screened Poisson surface reconstruction of an oriented point cloud."""

    function = staticmethod(poisson_reconstruction)

    @classmethod
    def main(cls, args: argparse.Namespace) -> int:
        """Reconstruct the oriented input points, save and plot the mesh."""
        points = cls.load(args)
        normals = np.asarray(points.normals)
        if not normals[np.isfinite(normals).all(1)].any():
            sys.exit(f"repsr: error: {args.input} has no normals (psr needs "
                     "oriented points; ipsr and fused do not)")
        if args.boundary == "dirichlet" and normals_point_inward(
                np.asarray(points.points), normals):
            if sys.stderr:   # there is none without a console
                sys.stderr.write(
                    "repsr: the normals point inward, they are turned around "
                    "(to keep them, e.g. for a room seen from inside, use "
                    "--boundary neumann)\n")
            normals = -normals
        vertices, triangles, _ = cls.function(
            np.asarray(points.points), normals,
            **cls.keywords(args), densities=False,
        )
        meshes = [cls.mesh(vertices, triangles)]
        cls.save(args, points, meshes)
        cls.plot(args, points, meshes)
        return 0
