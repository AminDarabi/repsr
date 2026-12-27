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
  only keep nodes near the samples (adaptive).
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
are derived, and the per-vertex density returned along with the mesh. All
sparse data (octree nodes, normal field) are sorted integer keys of the grid
of each depth; the B-spline operations are separable, one axis at a time.

Known differences from the C++ code: the density comes from k-NN instead of
a splatted kernel density, linear systems are solved by conjugate gradients
instead of Gauss-Seidel, on the whole matrix of a depth (the C++ code keeps a
few slices of it in memory), the active nodes are those within two cells of
the samples, and the boundary condition is Dirichlet by default (as iPSR;
Neumann in PoissonRecon and Open3D).

Example:
-------
>>> from repsr.psr import poisson_reconstruction
>>> vertices, triangles, densities = poisson_reconstruction(
...     points, normals, depth=8, point_weight=10.0)

"""

import argparse
import sys
from collections.abc import Sequence

import numpy as np
import scipy.sparse as sps
from scipy.sparse.csgraph import connected_components
from scipy.sparse.linalg import cg
from scipy.spatial import cKDTree

from repsr._solver import _SolverCLI
from repsr.utility import Boundary, normals_point_inward

# corner c of a cell sits at offset ((c >> 0) & 1, (c >> 1) & 1, (c >> 2) & 1)
_CORNERS = np.array([[(c >> a) & 1 for a in range(3)] for c in range(8)])
# the 27 offsets {-1, 0, 1}^3
_OFFSETS = np.stack(np.meshgrid(
    [-1, 0, 1], [-1, 0, 1], [-1, 0, 1], indexing="ij"), -1).reshape(-1, 3)
# refinement of a quadratic B-spline: cell j -> cells 2j + shift
_REFINE = np.array([-1, 0, 1, 2]), np.array([1.0, 3.0, 3.0, 1.0]) / 4

# Sparse grid data of depth d: sorted keys of the grid of (2^d + 1)^3 nodes
# (the cells of the depth use the same keys as their lowest corner), and the
# values at these keys.
_Sparse = tuple[np.ndarray, np.ndarray]


def _quadratic(t: np.ndarray) -> np.ndarray:
    """Quadratic B-spline centred at 0 (support ``(-1.5, 1.5)``)."""
    t = np.abs(t)
    inner, outer = 0.5, 1.5   # the knots
    return np.where(t < inner, 0.75 - t ** 2,
                    np.where(t < outer, 0.5 * (outer - t) ** 2, 0.0))


def _hat_quadratic_integrals() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Integrals of a hat function against the quadratic B-splines.

    On the unit grid, the integrals of the hat function of node 0 (and of its
    derivative) against the quadratic B-spline of cell ``o`` (centred at
    ``o + 1/2``), for the overlapping cells ``o = -2 .. 1``. Exact (3-point
    Gauss quadrature on each unit interval of the hat).
    """
    gx, gw = np.polynomial.legendre.leggauss(3)
    x = np.concatenate([(gx - 1) / 2, (gx + 1) / 2])
    w = np.concatenate([gw, gw]) / 2
    cells = np.arange(-2, 2)
    b = _quadratic(x[None] - cells[:, None] - 0.5) * w
    return cells, b @ (1 - np.abs(x)), b @ -np.sign(x)


_HAT_QUADRATIC = _hat_quadratic_integrals()


def _refined(table: np.ndarray) -> np.ndarray:
    """``table`` (over cells -2 .. 1) for the B-splines of the coarser grid.

    They are refined on the fly: node ``m`` and coarse cell ``j`` interact when
    ``m - 2 j`` is in -2 .. 4.
    """
    out = np.zeros(7)
    for shift, weight in zip(*_REFINE, strict=True):
        for cell, value in zip(_HAT_QUADRATIC[0], table, strict=True):
            out[shift - cell + 2] += weight * value
    return out


def _encode(ijk: np.ndarray, m: int) -> np.ndarray:
    """Integer key of grid coordinates ``ijk`` on an ``m^3`` grid."""
    ijk = ijk.astype(np.int64, copy=False)
    return (ijk[..., 0] * m + ijk[..., 1]) * m + ijk[..., 2]


def _decode(keys: np.ndarray, m: int) -> np.ndarray:
    """Inverse of :func:`_encode`."""
    return np.stack([keys // (m * m), (keys // m) % m, keys % m], -1)


def _lookup(sorted_keys: np.ndarray, query: np.ndarray) -> np.ndarray:
    """Index of every ``query`` key in ``sorted_keys``, -1 if absent."""
    if len(sorted_keys) == 0:
        return -np.ones(query.shape, dtype=np.int64)
    idx = np.minimum(np.searchsorted(sorted_keys, query), len(sorted_keys) - 1)
    return np.where(sorted_keys[idx] == query, idx, -1)


def _sort(keys: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Sorting order of ``keys`` and the start of every run of equal keys.

    Faster than ``np.unique`` with inverse; the stable sort is the fastest on
    keys made of a few sorted parts, as most of them here.
    """
    order = np.argsort(keys, kind="stable")
    keys = keys[order]
    start = np.r_[True, keys[1:] != keys[:-1]][:len(keys)]
    return order, np.flatnonzero(start)


def _unique(keys: np.ndarray) -> np.ndarray:
    """Sorted unique keys."""
    keys = np.sort(keys, kind="stable")
    return keys[np.r_[True, keys[1:] != keys[:-1]]] if len(keys) else keys


def _merge(keys: np.ndarray, vals: np.ndarray) -> _Sparse:
    """Sum the values of duplicated keys (sparse grid data, sorted keys)."""
    if len(keys) == 0:
        return keys, vals
    order, start = _sort(keys)
    return keys[order[start]], np.add.reduceat(vals[order], start, axis=0)


# it needs all of them: the data, the grid and the filter
def _convolve(  # noqa: PLR0913
    keys: np.ndarray, vals: np.ndarray, m: int, axis: int, *,
    shifts: np.ndarray, weights: np.ndarray, size: int, refine: bool = False,
    total: bool = False, nodes: np.ndarray | None = None,
) -> _Sparse:
    """One axis of a separable convolution of sparse data on the grid ``m^3``.

    The value at a grid point is added, times ``weights[k]``, ``shifts[k]``
    further along ``axis`` (after doubling the coordinate when ``refine``);
    the points outside ``[0, size)`` are dropped. The nodes (``size == m``)
    are moved to the border instead: the hats of the border nodes continue
    outside the domain as constants, where the splines of the border cells
    reach. The components of a value are summed when ``total``, and only the
    values at ``nodes`` (sorted keys) are kept when they are given.
    """
    stride = m ** (2 - axis)
    coord = keys // stride % m
    if refine:
        keys, coord = keys + coord * stride, 2 * coord
    out_keys, out_vals = [], []
    for shift, weight in zip(shifts, weights, strict=True):
        to = coord + shift
        if size == m:
            to = np.clip(to, 0, m - 1)
        moved = keys + (to - coord) * stride
        ok = (to >= 0) & (to < size)
        if nodes is not None:
            ok &= _lookup(nodes, moved) >= 0
        out_keys.append(moved[ok])
        out_vals.append(vals[ok] @ weight if total else vals[ok] * weight)
    return _merge(np.concatenate(out_keys), np.concatenate(out_vals))


def _splat(x: np.ndarray, v: np.ndarray, depth: int) -> _Sparse:
    """Splat the vectors ``v`` at ``x`` on the cells of a depth.

    With the quadratic B-splines of the cells, normalised to a unit integral.
    """
    res = 1 << depth
    g = x * res
    cell = np.clip(np.floor(g).astype(np.int64), 0, res - 1)
    t = g - cell - 0.5
    w = np.stack([0.5 * (0.5 - t) ** 2, 0.75 - t ** 2, 0.5 * (0.5 + t) ** 2])
    keys = _encode(cell, res + 1)[None] + _encode(_OFFSETS, res + 1)[:, None]
    weight = (w[_OFFSETS[:, 0] + 1, :, 0] * w[_OFFSETS[:, 1] + 1, :, 1] *
              w[_OFFSETS[:, 2] + 1, :, 2]).reshape(-1, 1)
    vals = np.tile(v * res ** 3, (len(_OFFSETS), 1)) * weight
    moved = cell[None] + _OFFSETS[:, None]
    ok = np.all((moved >= 0) & (moved < res), axis=2).ravel()
    return _merge(keys.ravel()[ok], vals[ok])


def _divergence(
    keys: np.ndarray, field: np.ndarray, res: int, *, refine: bool = False,
    nodes: np.ndarray | None = None,
) -> _Sparse:
    """Project a quadratic B-spline field on the gradients of the hats.

    ``field``: its coefficients on the cells ``keys`` of the grid ``res``, or
    of the grid ``res / 2`` when ``refine``. The hat functions are the ones of
    the grid ``res``: returns the node keys and ``<grad phi_m, V>``, only for
    ``nodes`` (sorted keys) when they are given. Separable:
    ``(G x M x M) V_x + (M x G x M) V_y + (M x M x G) V_z``.
    """
    cells, mass, grad = _HAT_QUADRATIC
    shifts = -cells
    if refine:
        shifts, mass, grad = np.arange(-2, 5), _refined(mass), _refined(grad)
    for axis, last in enumerate((False, False, True)):
        weights = np.where(np.arange(3) == axis, grad[:, None],
                           mass[:, None] / res)
        keys, field = _convolve(
            keys, field, res + 1, axis, shifts=shifts, weights=weights,
            size=res + 1, refine=refine, total=last,
            nodes=nodes if last else None)
    return keys, field


def _restrict(keys: np.ndarray, vals: np.ndarray, res: int) -> _Sparse:
    """Restrict values on the hats of the grid ``2 res`` to the grid ``res``.

    A coarse hat is the sum of the fine hats with weights 1/2, 1, 1/2 along
    every axis.
    """
    m = 2 * res + 1
    for axis in range(3):
        stride = m ** (2 - axis)
        coord = keys // stride % m
        half = keys - (coord - coord // 2) * stride
        odd = coord % 2 == 1
        keys, vals = _merge(
            np.concatenate([half, half[odd] + stride]),
            np.concatenate([np.where(odd, 0.5, 1.0) * vals, 0.5 * vals[odd]]))
    return _encode(_decode(keys, m), res + 1), vals


def _basis(x: np.ndarray, res: int) -> tuple[np.ndarray, np.ndarray]:
    """Hat functions of a depth that are non-zero at the points ``x``.

    Returns the keys (on the node grid ``res + 1``) of the 8 corners of the
    cell containing each point and the values of their hat functions, both
    ``(n, 8)``.
    """
    g = x * res
    cell = np.clip(np.floor(g).astype(np.int64), 0, res - 1)
    f = g - cell
    w = np.stack([1 - f, f], -1)
    values = (w[:, 0, _CORNERS[:, 0]] * w[:, 1, _CORNERS[:, 1]] *
              w[:, 2, _CORNERS[:, 2]])
    return _encode(cell, res + 1)[:, None] + _encode(_CORNERS, res + 1), values


def _dilate(cells: np.ndarray, m: int, shifts: Sequence[int]) -> np.ndarray:
    """Sorted keys (on the grid ``m``) of the ``cells`` moved by ``shifts``.

    These are the cells ``cells + s`` for every ``s`` in ``shifts^3``, e.g.
    ``range(-1, 2)`` for the cells within one cell (separable: one axis at a
    time).
    """
    keys = _unique(_encode(cells, m))
    for axis, stride in enumerate((m * m, m, 1)):
        coord = _decode(keys, m)[:, axis]
        keys = _unique(np.concatenate([
            keys[(coord + s >= 0) & (coord + s < m)] + s * stride
            for s in shifts]))
    return keys


def _gather(
    x: np.ndarray, w: np.ndarray, res: int, region: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Centroids and total weights of the samples per cell of a depth.

    Only the cells of ``region`` (sorted keys) are kept when it is given.
    """
    keys = _encode(np.clip(np.floor(x * res).astype(np.int64), 0, res - 1),
                   res)
    if region is not None:
        keep = _lookup(region, keys) >= 0
        x, w, keys = x[keep], w[keep], keys[keep]
    _, inv = np.unique(keys, return_inverse=True)
    total = np.bincount(inv, w)
    centroid = np.stack([np.bincount(inv, w * x[:, i]) for i in range(3)], 1)
    return centroid / total[:, None], total


class _Depth:
    """Active nodes (sorted keys) and solved coefficients of one depth."""

    def __init__(self, depth: int, node_keys: np.ndarray) -> None:
        self.depth = depth
        self.res = 1 << depth
        self.keys = node_keys
        self.coeffs = np.zeros(len(node_keys))
        self.complete = len(node_keys) == (self.res + 1) ** 3

    def evaluate(self, x: np.ndarray) -> np.ndarray:
        """Value of this depth's part of the indicator function at ``x``."""
        idx, values = _basis(x, self.res)
        if not self.complete:
            idx = _lookup(self.keys, idx)
        return (np.where(idx >= 0, self.coeffs[idx], 0.0) * values).sum(1)


def _evaluate(depths: list, x: np.ndarray) -> np.ndarray:
    """Value of the indicator function (sum over ``depths``) at ``x``."""
    out = np.zeros(len(x))
    for dep in depths:
        out += dep.evaluate(x)
    return out


def _stiffness(nodes: np.ndarray, offset: np.ndarray, res: int) -> np.ndarray:
    """Entries ``<grad phi_n, grad phi_{n + offset}>`` of the stiffness matrix.

    For the trilinear functions on the grid of spacing ``h = 1 / res``: tensor
    products of the 1D mass and stiffness matrices, whose diagonal is halved on
    the domain boundary (Neumann condition).
    """
    h = 1.0 / res
    end = (nodes == 0) | (nodes == res)
    m1 = np.where(offset == 0, np.where(end, 2.0, 4.0) * h / 6, h / 6)
    k1 = np.where(offset == 0, np.where(end, 1.0, 2.0) / h, -1.0 / h)
    return (k1[:, 0] * m1[:, 1] * m1[:, 2] + m1[:, 0] * k1[:, 1] * m1[:, 2] +
            m1[:, 0] * m1[:, 1] * k1[:, 2])


# it needs all of them: the data of the system, and the options of the solver
def _solve_depth(  # noqa: PLR0913
    dep: _Depth, coarser: _Depth | None, points: np.ndarray,
    weights: np.ndarray, divergence: _Sparse, *, cg_tol: float, cg_iters: int,
    boundary: Boundary,
) -> _Depth:
    """Solve for the coefficients of ``dep``.

    With the screening ``points`` (cell centroids) and ``weights`` of the
    depth, given ``coarser``: the indicator function of the coarser depths, as
    a trilinear function of the previous depth (``None`` for depth 0). Returns
    the indicator function up to this depth, on the nodes around the active
    ones.
    """
    res, keys = dep.res, dep.keys
    n = len(keys)
    nodes = _decode(keys, res + 1)
    ring = _dilate(nodes, res + 1, range(-1, 2))
    chi_ring = np.zeros(len(ring)) if coarser is None else \
        coarser.evaluate(_decode(ring, res + 1) / res)
    in_ring = _lookup(ring, keys)
    active = -np.ones(len(ring), dtype=np.int32)
    active[in_ring] = np.arange(n)

    # A row of the matrix has 27 entries, for a node and its neighbours. The
    # matrix is most of the memory: it is written once, in the arrays of the
    # CSR matrix, and never copied. First the stiffness, with the gradient
    # term of the coarser solution; only the nodes on the domain boundary miss
    # neighbours or have other stencil values.
    cols = np.empty((n, len(_OFFSETS)), dtype=np.int32)
    vals = np.empty((n, len(_OFFSETS)))
    rhs = np.zeros(n)
    edge = np.flatnonzero(np.any((nodes == 0) | (nodes == res), axis=1))
    for o, offset in enumerate(_OFFSETS):
        if offset[2] == -1:
            # The ring holds whole z-runs: one lookup for the three offsets
            # (dx, dy, -1 / 0 / 1), whose keys are consecutive.
            middle = _lookup(ring, keys + _encode(offset, res + 1) + 1)
        neighbour = middle + offset[2]
        k = np.full(n, _stiffness(np.ones((1, 3)), offset, res)[0])
        k[edge] = _stiffness(nodes[edge], offset, res)
        moved = nodes[edge] + offset
        outside = edge[np.any((moved < 0) | (moved > res), axis=1)]
        neighbour[outside] = k[outside] = 0   # none: any node, times zero
        rhs -= k * chi_ring[neighbour]
        cols[:, o], vals[:, o] = active[neighbour], k

    # Divergence of the normal field <grad phi_n, V> (given on the nodes).
    idx = _lookup(keys, divergence[0])
    rhs += np.bincount(idx[idx >= 0], divergence[1][idx >= 0], minlength=n)

    # Screening targets, and the screening matrix: its entries are between the
    # corners of a cell, which are neighbours.
    corners, values = _basis(points, res)
    idx = _lookup(keys, corners)
    # a check of this code, not of the input: it always holds
    covered = np.all(idx >= 0)
    assert covered, "samples not covered by the active nodes"  # noqa: S101
    chi = 0.0 if coarser is None else coarser.evaluate(points)
    target = (weights * (0.5 - chi))[:, None] * values
    rhs += np.bincount(idx.ravel(), target.ravel(), minlength=n)
    for i, corner in enumerate(_CORNERS):
        for j, other in enumerate(_CORNERS):
            o = _encode(other - corner + 1, 3)   # the place in _OFFSETS
            np.add.at(vals[:, o], idx[:, i],
                      weights * values[:, i] * values[:, j])

    # The entries without an active neighbour stay in the matrix, as zeros.
    vals *= cols >= 0
    np.maximum(cols, 0, out=cols)
    if boundary == "dirichlet":
        # Zero at the nodes on the domain boundary: the conjugate gradients
        # start from zeros, and with rows of zeros these stay.
        vals[edge] = rhs[edge] = 0
    matrix = sps.csr_matrix((
        vals.ravel(), cols.ravel(),
        np.arange(0, vals.size + 1, len(_OFFSETS))), shape=(n, n))
    diag = vals[:, len(_OFFSETS) // 2]   # the offset (0, 0, 0)
    precond = sps.diags(1.0 / np.where(diag > 0, diag, 1.0))
    dep.coeffs, _ = cg(
        matrix, rhs, rtol=cg_tol, maxiter=cg_iters, M=precond)
    total = _Depth(dep.depth, ring)
    total.coeffs = chi_ring
    total.coeffs[in_ring] += dep.coeffs
    return total


def _find_leaves(leaves: dict, cells: np.ndarray) -> tuple[np.ndarray, ...]:
    """Leaves of an octree which hold the ``cells`` of the finest grid.

    Returns their number, counted through ``leaves`` (as :func:`_surface`; -1
    outside the domain), and their size in cells of the finest grid (0 there).
    """
    finest = max(leaves)
    first = np.cumsum([0, *(len(keys) for keys in leaves.values())])
    first_leaf = dict(zip(leaves, first[:-1], strict=True))
    number = np.full(cells.shape[:-1], -1, dtype=np.int64)
    size = np.zeros(cells.shape[:-1], dtype=np.int64)
    left = np.nonzero(np.all((cells >= 0) & (cells < 1 << finest), axis=-1))
    for d in sorted(leaves, reverse=True):
        index = _lookup(
            leaves[d], _encode(cells[left] >> (finest - d), 1 << d))
        found = tuple(a[index >= 0] for a in left)
        number[found] = first_leaf[d] + index[index >= 0]
        size[found] = 1 << (finest - d)
        left = tuple(a[index < 0] for a in left)
    return number, size


def _surface(leaves: dict, values: dict) -> tuple[np.ndarray, np.ndarray]:
    """Zero set of a function given at the corners of the leaves of an octree.

    Without cracks between leaves of different depths (as PoissonRecon; Kazhdan
    et al., "Unconstrained Isosurface Extraction on Arbitrary Octrees", 2007).

    ``leaves[d]``: the sorted keys of the leaves of depth ``d``; ``values[d]``:
    the function at their 8 corners (positive inside, one value per corner
    whatever the leaf). Returns the vertices, in the unit cube, and triangles.

    * A vertex on every edge with a change of sign. Where leaves of several
      depths meet, the edges are the ones of the finest.
    * Segments on every face between two leaves (the one of the finer leaf):
      going round its border, from each vertex where it enters the inside to
      the next one, where it leaves it. Both leaves get the same segments,
      whatever their depths: there are no cracks.
    * The segments of a leaf form closed loops, filled by :func:`_fill`.
    """
    finest = max(leaves)
    res = 1 << finest

    # The leaves with a change of sign, the finest ones first: the keys of
    # their corners on the finest grid, their size and values.
    nodes, sizes, corners = [], [], []
    for d in sorted(leaves, reverse=True):
        inside = values[d] > 0
        crossed = inside.any(1) & ~inside.all(1)
        nodes.append(_encode((_decode(
            leaves[d][crossed], 1 << d)[:, None] + _CORNERS) << (finest - d),
            res + 1))
        sizes.append(np.full(len(nodes[-1]), 1 << (finest - d)))
        corners.append(values[d][crossed])
    nodes, sizes, corners = (
        np.concatenate(a) for a in (nodes, sizes, corners))

    vertices, borders, count = [], [], 0
    for axis in range(3):
        # The edges with a change of sign: lower end, length, values.
        low = np.flatnonzero(_CORNERS[:, axis] == 0)
        high = low + (1 << axis)
        leaf, edge = np.nonzero(
            (corners[:, low] > 0) != (corners[:, high] > 0))
        key, first = np.unique(nodes[leaf, low[edge]], return_index=True)
        leaf, edge = leaf[first], edge[first]
        start, length = _decode(key, res + 1), sizes[leaf]
        va, vb = corners[leaf, low[edge]], corners[leaf, high[edge]]

        # The four leaves around it. An edge longer than one of them is not
        # an edge of the octree: its parts are.
        b, c = (axis + 1) % 3, (axis + 2) % 3
        shift = np.zeros((2, 2, 3), dtype=np.int64)
        shift[0, :, b] = shift[:, 0, c] = -1
        cells = start[:, None, None] + shift
        around, size = _find_leaves(leaves, cells)
        whole = np.all((size == 0) | (size >= length[:, None, None]), (1, 2))
        start, length, va, vb, cells, around, size = (
            a[whole] for a in (start, length, va, vb, cells, around, size))
        number = count + np.arange(len(start))
        count += len(start)
        vertex = start.astype(np.float64)
        vertex[:, axis] += length * va / (va - vb)
        vertices.append(vertex / res)

        # The four faces around it. Seen from above, the edge is the bottom,
        # right, top or left side of the face: its place on the border,
        # counterclockwise from the lower left corner.
        for normal, side, begin, sign in (
                (c, 1, 0, 1), (b, 0, 1, 1), (c, 0, 3, -1), (b, 1, 4, -1)):
            pair = np.s_[:, side] if normal == c else np.s_[:, :, side]
            below, above = around[pair].T
            use = below != above   # else, not a face but the same leaf
            s = size[pair][use]
            s = np.where(s.min(1) > 0, s.min(1), s.max(1))
            face = cells[pair][use, 1] // s[:, None] * s[:, None]
            borders.append(np.stack([
                _encode(face, res + 1) * 3 + normal,
                begin * s + sign * (start[use, axis] - face[:, axis]),
                (va[use] <= 0) == (sign > 0),
                number[use], below[use], above[use]]))

    # The segments: from the vertices where the border enters the inside to
    # the next ones.
    face, place, enters, vertex, below, above = np.concatenate(borders, 1)
    order = np.lexsort((place, face))
    face, enters, vertex, below, above = (
        a[order] for a in (face, enters, vertex, below, above))
    first = np.flatnonzero(np.diff(face, prepend=-1))
    following = np.arange(1, len(face) + 1)
    following[np.append(first, len(face))[1:] - 1] = first
    enters = np.flatnonzero(enters)
    u, v = vertex[enters], vertex[following[enters]]

    # Outward for the leaf below the face, reversed for the one above.
    leaf = np.concatenate([below[enters], above[enters]])
    u, v = np.concatenate([u, v]), np.concatenate([v, u])
    kept = leaf >= 0
    return _fill(np.concatenate(vertices), u[kept], v[kept], leaf[kept])


def _fill(
    vertices: np.ndarray, u: np.ndarray, v: np.ndarray, leaf: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Fill the closed loops formed, in every leaf, by segments.

    The segments go from the vertices ``u`` to ``v``. A loop is filled with
    triangles around its centre, a new vertex. Returns all the vertices, the
    new ones at the end, and the triangles ``(u, v, centre)``.
    """
    # a segment is followed by the one of the leaf which starts at its end
    n = len(leaf)
    start = leaf * len(vertices) + u
    order = np.argsort(start)
    following = order[np.searchsorted(
        start, leaf * len(vertices) + v, sorter=order)]
    loop = connected_components(sps.csr_matrix(
        (np.ones(n), following, np.arange(n + 1)), shape=(n, n)))[1]
    length = np.bincount(loop)

    # Two segments go along an edge and back: nothing to fill. Three are not
    # merged into one triangle: every face votes in the normal update of iPSR,
    # and with fewer, larger faces it converged later on noisy points.
    smallest = 3
    kept = length >= smallest
    centre = np.stack([np.bincount(loop, vertices[u, i])
                       for i in range(3)], 1)[kept] / length[kept, None]
    number = len(vertices) + np.cumsum(kept) - 1
    return np.concatenate([vertices, centre]), \
        np.stack([u, v, number[loop]], 1)[kept[loop]]


def _fewer_triangles(
    vertices: np.ndarray, triangles: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Fill the loops of :func:`_fill` with about half as many triangles.

    From the vertex of a loop which is the nearest to its centre, and not
    around the centre. Except where a diagonal of the loop would lie in a face
    of the leaf: the leaf on the other side of it could have the same diagonal,
    and this edge would have four triangles.
    """
    u, v, centre = triangles.T
    first = centre.min(initial=len(vertices))   # the centres are at the end
    loop = centre - first
    order = np.lexsort((
        np.linalg.norm(vertices[u] - vertices[centre], axis=1), loop))
    nearest = order[np.flatnonzero(np.diff(loop[order], prepend=-1))]
    start, second = u[nearest][loop], v[nearest][loop]

    # a triangle for every segment which does not touch the start; the
    # diagonals are the sides of these triangles which are not in the loop
    kept = (u != start) & (v != start)
    flat = kept & (u != second) & np.any(
        vertices[u] == vertices[start], axis=1)
    around = np.zeros(len(vertices) - first, dtype=bool)
    around[loop[flat]] = True
    number = first + np.cumsum(around) - 1
    third = np.where(around[loop], number[loop], start)
    return np.concatenate([vertices[:first], vertices[first:][around]]), \
        np.stack([u, v, third], 1)[kept | around[loop]]


def _leaves(
    keys: list[np.ndarray], regions: Sequence[np.ndarray], base: int,
) -> tuple[dict, dict, dict]:
    """Leaves of the octree, with values on the nodes ``keys[d]``.

    Its cells of depth ``d`` are ``regions[d]`` (all of them up to ``base``).
    Returns the sorted keys of the leaves for every depth, the index of the
    node at each of their 8 corners, and the nodes which every depth
    ``d > base`` shares with the coarser one: their indices in both.
    """
    finest = len(keys) - 1
    shared = {}
    for d in range(finest, base, -1):
        ijk = _decode(keys[d], (1 << d) + 1)
        fine = np.flatnonzero(np.all(ijk % 2 == 0, axis=1))
        coarse = _lookup(keys[d - 1],
                         _encode(ijk[fine] // 2, (1 << d) // 2 + 1))
        shared[d] = fine[coarse >= 0], coarse[coarse >= 0]

    leaves, corners = {}, {}
    cells = regions[base]
    for d in range(base, finest + 1):
        r = 1 << d
        if d < finest:   # split where the next depth has cells
            split = np.isin(cells, _encode(
                _decode(regions[d + 1], 2 * r) // 2, r))
            children = _decode(cells[split], r)[:, None] * 2 + _CORNERS
            children = np.sort(_encode(children, 2 * r), axis=None)
            cells = cells[~split]
        # corners 4..7 are above corners 0..3: the next keys
        idx = _lookup(keys[d], _encode(
            _decode(cells, r), r + 1)[:, None] + _encode(_CORNERS[:4], r + 1))
        leaves[d] = cells
        corners[d] = np.concatenate([idx, idx + 1], 1)
        if d < finest:
            cells = children
    return leaves, corners, shared


def _extract(
    totals: list[_Depth], octree: tuple[dict, dict, dict], iso: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Iso-surface of the indicator function on the leaves of the ``octree``.

    ``octree``: from :func:`_leaves`. ``totals[d]``: the function up to depth
    ``d``, around its active nodes.
    """
    leaves, corners, shared = octree
    # The whole function at the nodes of every depth: the finer depths only
    # change the nodes which they share.
    nodal = [total.coeffs - iso for total in totals]
    for d, (fine, coarse) in shared.items():
        nodal[d - 1][coarse] = nodal[d][fine]
    return _surface(leaves, {d: nodal[d][corners[d]] for d in leaves})


def _active(
    samples: np.ndarray, top: np.ndarray, d: int, full_depth: int, *,
    fewer_cells: bool,
) -> tuple[np.ndarray, np.ndarray | None, np.ndarray]:
    """Cells and nodes of depth ``d`` of the octree.

    Returns three arrays of sorted keys:

    * the cells: all of them up to ``full_depth``, then the ones within two
      cells of a sample refined to the depth, ``top`` (within one cell at the
      finest depth with ``fewer_cells``);
    * the cells of the coarser depth whose normal field the right-hand side
      needs, one parent cell farther (None: all of them);
    * the nodes, which are the corners of the cells.
    """
    r = 1 << d
    if d <= full_depth:
        return (np.arange(r ** 3, dtype=np.int64), None,
                np.arange((r + 1) ** 3, dtype=np.int64))
    occupied = np.clip(np.floor(samples[top >= d] * r), 0, r - 1)
    near = 1 if fewer_cells and d == top.max() else 2
    region = _dilate(occupied, r, range(-near, near + 1))
    feed = _dilate(occupied // 2, r // 2 + 1, range(-near - 1, near + 2))
    return region, feed, _dilate(_decode(region, r), r + 1, (0, 1))


def _right_hand_side(
    samples: np.ndarray, inward: np.ndarray, level: np.ndarray,
    nodes: Sequence[np.ndarray], feed: Sequence[np.ndarray | None],
) -> list[_Sparse]:
    """``<grad phi, V>`` for the active ``nodes`` of every depth.

    The normal field is the sum of the quadratic splats of every depth: the
    ``inward`` normals (times the areas) of the ``samples``, split between the
    two depths around ``level``. The right-hand side of depth d adds the
    projection of the splats of finer depths (restricted depth by depth) and of
    the coarser ones (refined depth by depth, only on the cells ``feed`` near
    the active ones). Both are exact, except at the border of the domain, where
    the refinement drops the splines of the cells outside.
    """
    finest = len(nodes) - 1
    top = np.maximum(np.ceil(level).astype(np.int64), 0)
    frac = np.where(top > 0, 1 - (top - level), 1.0)
    splats = []
    for d in range(finest + 1):
        here = np.concatenate([top == d, top == d + 1])
        weight = np.concatenate([frac, 1 - frac])[here]
        splats.append(_splat(
            np.concatenate([samples, samples])[here],
            np.concatenate([inward, inward])[here] * weight[:, None], d))
    divergence = [None] * (finest + 1)
    for d in range(finest, -1, -1):
        part = _divergence(*splats[d], 1 << d)
        if d < finest:
            finer = _restrict(*divergence[d + 1], 1 << d)
            part = _merge(np.concatenate([part[0], finer[0]]),
                          np.concatenate([part[1], finer[1]]))
        divergence[d] = part
    shifts, weights = _REFINE
    field = splats[0]
    for d in range(1, finest + 1):
        r = 1 << d
        if feed[d] is not None:
            keep = _lookup(feed[d], field[0]) >= 0
            field = field[0][keep], field[1][keep]
        field = _encode(_decode(field[0], r // 2 + 1), r + 1), field[1]
        part = _divergence(*field, r, refine=True, nodes=nodes[d])
        divergence[d] = _merge(np.concatenate([divergence[d][0], part[0]]),
                               np.concatenate([divergence[d][1], part[1]]))
        if d < finest:
            for axis in range(3):
                field = _convolve(*field, r + 1, axis, shifts=shifts,
                                  weights=weights, size=r, refine=True)
            field = _merge(np.concatenate([field[0], splats[d][0]]),
                           np.concatenate([field[1], splats[d][1]]))
    return divergence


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
    fewer_cells: bool = False,
    fewer_triangles: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    """Screened Poisson surface reconstruction of an oriented point cloud.

    Parameters
    ----------
    points : np.ndarray
        ``(n, 3)`` sample positions
    normals : np.ndarray
        ``(n, 3)`` outward normals (need not be unit length)
    depth : int, optional
        Maximum octree depth (grid of at most ``2^depth`` cells per axis),
        by default 8. As in PoissonRecon, sparse regions stop refining earlier.
    full_depth : int, optional
        Depths up to this one are complete grids, by default 5
    samples_per_node : float, optional
        Number of samples per octree cell at the splatting depth, by default
        1.5 (as Open3D)
    point_weight : float, optional
        Screening weight alpha, by default 2.0 (as Open3D / PoissonRecon
        with first-order elements; iPSR uses 10)
    scale : float, optional
        Ratio between the reconstruction cube and the bounding box,
        by default 1.1
    k_area : int, optional
        Neighbours used to estimate the area of each sample, by default 16
    cg_tol, cg_iters : float, int, optional
        Relative tolerance and maximum iterations of the conjugate gradient
        solve of every depth (PoissonRecon also solves approximately, with 8
        Gauss-Seidel sweeps per depth)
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
    fewer_cells : bool, optional
        Keep the octree cells within one cell of the samples at the finest
        depth (which has most of the cells), by default False (two, as at the
        other depths): less time and memory where the samples are dense, a
        little less accurate where they are sparse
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
        at every vertex (to trim low density regions, as Open3D's densities).

    """
    points = np.asarray(points, dtype=np.float64)
    # a normal which is not finite counts as a null one: no direction
    normals = np.asarray(normals, dtype=np.float64)
    normals = np.where(
        np.isfinite(normals).all(1, keepdims=True), normals, 0.0)
    if not normals.any():
        error_message = "all the normals are zero or not finite"
        raise ValueError(error_message)
    if boundary not in ("neumann", "dirichlet"):
        error_message = f"Unknown boundary: {boundary}"
        raise ValueError(error_message)

    # Map the points into the unit cube.
    low, high = points.min(0), points.max(0)
    size = (high - low).max() * scale
    origin = (low + high) / 2 - size / 2
    x = (points - origin) / size

    # Area of each sample from its k nearest neighbours (sampling density).
    tree = cKDTree(x)
    k = min(k_area, len(x) - 1)
    area = np.pi * tree.query(x, k + 1, workers=-1)[0][:, -1] ** 2 / k \
        if k > 0 else np.ones(len(x))
    tiny = 1e-12   # shorter vectors have no direction
    unit = normals / np.maximum(
        np.linalg.norm(normals, axis=1, keepdims=True), tiny)

    # Merge the samples falling in the same finest cell (as PoissonRecon):
    # summed normal direction, magnitude spn * area.
    res = 1 << depth
    cells = np.clip(np.floor(x * res).astype(np.int64), 0, res - 1)
    _, group = np.unique(_encode(cells, res), return_inverse=True)
    count = np.bincount(group).astype(np.float64)
    samples = np.stack([np.bincount(group, x[:, i]) for i in range(3)], 1)
    samples /= count[:, None]
    direction = np.stack([np.bincount(group, unit[:, i]) for i in range(3)], 1)
    length = np.linalg.norm(direction, axis=1)
    sample_area = samples_per_node * np.bincount(group, area)
    inward = -direction / np.maximum(length, tiny)[:, None] * \
        sample_area[:, None] * (length > tiny)[:, None]
    screen = point_weight * samples_per_node * area.mean()

    # Splatting depth: where a cell holds samples_per_node samples, split
    # between the two nearest depths; no refinement beyond it.
    level = np.clip(-np.log(np.maximum(sample_area / count, 1e-99)) /
                    np.log(4), 0, depth)
    top = np.maximum(np.ceil(level).astype(np.int64), 0)
    finest = max(int(top.max()), 1)
    full_depth = min(max(full_depth, 1), finest)

    # The octree, and the right-hand side <grad phi, V> of every depth.
    regions, feed, nodes = zip(*(
        _active(samples, top, d, full_depth, fewer_cells=fewer_cells)
        for d in range(finest + 1)), strict=True)
    depths = [_Depth(d, keys) for d, keys in enumerate(nodes)]
    divergence = _right_hand_side(samples, inward, level, nodes, feed)

    # Cascadic solve, coarse to fine; ``totals[d]`` is the indicator function
    # up to depth d, as a trilinear function of that depth near its active
    # nodes (the complete depths are thus collapsed into one).
    totals = []
    for d, dep in enumerate(depths):
        centroid, weight = _gather(samples, count, dep.res,
                                   regions[d] if d > full_depth else None)
        totals.append(_solve_depth(
            dep, totals[-1] if d else None, centroid,
            screen * dep.res * weight, divergence[d], cg_tol=cg_tol,
            cg_iters=cg_iters, boundary=boundary))
    del divergence
    solved = [totals[full_depth], *depths[full_depth + 1:]]
    iso = np.average(_evaluate(solved, samples), weights=count)
    vertices, triangles = _extract(totals, _leaves(
        [total.keys for total in totals], regions, full_depth), iso)
    if fewer_triangles:
        vertices, triangles = _fewer_triangles(vertices, triangles)
    if not densities:
        return vertices * size + origin, triangles, None
    k = max(k, 1)
    radius = tree.query(vertices, [k], workers=-1)[0][:, 0]
    return vertices * size + origin, triangles, -np.log(
        samples_per_node * np.pi * radius ** 2 / k) / np.log(4)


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
