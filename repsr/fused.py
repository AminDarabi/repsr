# Copyright (c) 2024-2026 Amin Darabi
# SPDX-License-Identifier: BSD-2-Clause
#
# This project started as a course project (IFT6113, Université de Montréal,
# Fall 2024) and has been developed further since then.
"""Fused iterative Poisson surface reconstruction (iPSR inside the PSR solver).

iPSR [Hou et al. 2022] treats screened PSR as a black box: every iteration
rebuilds the octree, the density estimate, the linear systems and solves them
from scratch, although only the normals change. Here the iPSR loop runs
inside :mod:`repsr.psr`:

* Everything that depends only on the point positions is built once: the
  samples and their density, the octree (active nodes of every depth), the
  stiffness + screening matrices, the interpolation between depths, the
  KD-trees, and the sparse matrices giving the right-hand side from the
  normals (it is linear in the normals). An iteration applies these
  matrices to the normals, re-solves with conjugate gradients started from
  the previous solution, extracts the surface and updates the normals.
* As iPSR, the indicator function vanishes on the domain boundary
  (Dirichlet) by default, which fixes the global sign of the normals.
* The points which are not on the surface are left out, and the noise of the
  others limits the depth of the iterations: in cells smaller than the noise
  the surface follows the noise, and its normals are wrong.

The discretisation is the one of :func:`repsr.psr.poisson_reconstruction`
(the same matrices for every depth), and the normal update is the one of
iPSR: every face adds its area-weighted normal to its ``k`` nearest samples.
The loop stops as iPSR, when the average of the largest normal changes is
below ``threshold`` (0.175), but over 1% of the samples (``stop_fraction``)
and not 0.1%: the result is about the same, in fewer iterations.

Example:
-------
>>> import open3d as o3d
>>> import repsr
>>> points = o3d.io.read_point_cloud("bunny.ply")
>>> meshes, normals = repsr.fused_iterative_reconstruction(points)

"""

import argparse
from collections.abc import Callable
from functools import partial

import numpy as np
import open3d as o3d
import scipy.sparse as sps
import tqdm
from scipy.sparse.linalg import cg
from scipy.spatial import cKDTree

from repsr.ipsr import IPSR
from repsr.psr import (
    _CORNERS,
    _HAT_QUADRATIC,
    _OFFSETS,
    _REFINE,
    _active,
    _basis,
    _decode,
    _Depth,
    _dilate,
    _encode,
    _evaluate,
    _extract,
    _gather,
    _leaves,
    _lookup,
    _refined,
    _sort,
    _stiffness,
    _unique,
)
from repsr.utility import (
    Boundary,
    InitMethod,
    estimate_noise,
    find_outliers,
    initial_normal,
)


def _rows(
    cols: np.ndarray, vals: np.ndarray, shape: tuple[int, int],
) -> sps.csr_matrix:
    """CSR matrix from per-row columns and values (columns -1 skipped)."""
    stored = (cols >= 0) & (vals != 0)
    indptr = np.concatenate([[0], np.cumsum(stored.sum(1))])
    return sps.csr_matrix((vals[stored], cols[stored], indptr), shape=shape)


def _sorted_rows(
    keys: np.ndarray, cols: np.ndarray, vals: np.ndarray, size: int,
) -> tuple[np.ndarray, sps.csr_matrix]:
    """Sorted unique ``keys``, and a sparse matrix with a row for each.

    The CSR matrix (keys x ``size``) of the entries ``vals`` at the rows
    ``keys`` and columns ``cols``.
    """
    order, start = _sort(keys)
    return keys[order[start]], sps.csr_matrix(
        (vals[order], cols[order], np.append(start, len(keys))),
        shape=(len(start), size))


def _evaluation(dep: _Depth, x: np.ndarray) -> sps.csr_matrix:
    """:meth:`repsr.psr._Depth.evaluate` at the points ``x``, as a matrix."""
    idx, values = _basis(x, dep.res)
    return _rows(_lookup(dep.keys, idx), values, (len(x), len(dep.keys)))


def _splat_matrix(
    x: np.ndarray, weights: np.ndarray, columns: np.ndarray, size: int,
    depth: int,
) -> tuple[np.ndarray, sps.csr_matrix]:
    """:func:`repsr.psr._splat` as a matrix.

    Returns the keys of the cells reached by the splats of the points ``x`` at
    a depth, and the sparse matrix (cells x ``size``) which splats the values
    of the columns ``columns`` (one per point), times ``weights``.
    """
    res = 1 << depth
    g = x * res
    cell = np.clip(np.floor(g).astype(np.int64), 0, res - 1)
    t = g - cell - 0.5
    w = np.stack([0.5 * (0.5 - t) ** 2, 0.75 - t ** 2, 0.5 * (0.5 + t) ** 2])
    keys = _encode(cell, res + 1)[None] + _encode(_OFFSETS, res + 1)[:, None]
    values = w[_OFFSETS[:, 0] + 1, :, 0] * w[_OFFSETS[:, 1] + 1, :, 1] * \
        w[_OFFSETS[:, 2] + 1, :, 2] * (weights * res ** 3)[None]
    moved = cell[None] + _OFFSETS[:, None]
    ok = np.all((moved >= 0) & (moved < res), axis=2)
    return _sorted_rows(
        keys[ok], np.broadcast_to(columns[None], keys.shape)[ok], values[ok],
        size)


# the parameters of _convolve, without the values and the weights
def _convolution(  # noqa: PLR0913
    keys: np.ndarray, m: int, axis: int, *, shifts: np.ndarray, size: int,
    refine: bool = False,
) -> tuple[np.ndarray, Callable[[np.ndarray], sps.csr_matrix]]:
    """:func:`repsr.psr._convolve` as a matrix.

    Returns the keys of the output, and a function giving, for the weights of
    the shifts, the sparse matrix (output x input) of this axis of the
    convolution. The matrices of different weights share their structure.
    """
    stride = m ** (2 - axis)
    coord = keys // stride % m
    if refine:
        keys, coord = keys + coord * stride, 2 * coord
    out, cols, taps = [], [], []
    for tap, shift in enumerate(shifts):
        to = coord + shift
        if size == m:
            to = np.clip(to, 0, m - 1)
        ok = np.flatnonzero((to >= 0) & (to < size))
        out.append(keys[ok] + (to - coord)[ok] * stride)
        cols.append(ok)
        taps.append(np.full(len(ok), tap))
    # the tap of every entry of the matrix (a node on the border may get
    # several taps of the same cell)
    out, taps = _sorted_rows(np.concatenate(out), np.concatenate(cols),
                             np.concatenate(taps), len(keys))

    def matrix(weights: np.ndarray) -> sps.csr_matrix:
        return sps.csr_matrix(
            (np.asarray(weights, dtype=np.float64)[taps.data], taps.indices,
             taps.indptr), shape=taps.shape)

    return out, matrix


def _restriction(
    keys: np.ndarray, res: int,
) -> tuple[np.ndarray, list[sps.csr_matrix]]:
    """:func:`repsr.psr._restrict` as matrices.

    Returns the keys on the grid ``res`` of the values on the nodes ``keys`` of
    the grid ``2 res``, and the sparse matrices of the three axes.
    """
    m = 2 * res + 1
    matrices = []
    for axis in range(3):
        stride = m ** (2 - axis)
        coord = keys // stride % m
        half = keys - (coord - coord // 2) * stride
        odd = np.flatnonzero(coord % 2 == 1)
        keys, matrix = _sorted_rows(
            np.concatenate([half, half[odd] + stride]),
            np.concatenate([np.arange(len(keys)), odd]),
            np.concatenate([np.where(coord % 2 == 1, 0.5, 1.0),
                            np.full(len(odd), 0.5)]), len(keys))
        matrices.append(matrix)
    return _encode(_decode(keys, m), res + 1), matrices


class _Divergence:
    """:func:`repsr.psr._divergence` as matrices.

    For every axis, the sparse matrices of the derivative and of the mass of
    the hat functions against the quadratic B-splines; ``keys`` are the nodes
    of the result.
    """

    def __init__(
        self, keys: np.ndarray, res: int, *, refine: bool = False,
    ) -> None:
        cells, mass, grad = _HAT_QUADRATIC
        shifts = -cells
        if refine:
            shifts, mass, grad = \
                np.arange(-2, 5), _refined(mass), _refined(grad)
        self.steps = []
        for axis in range(3):
            keys, matrix = _convolution(
                keys, res + 1, axis, shifts=shifts, size=res + 1,
                refine=refine)
            self.steps.append((matrix(grad), matrix(mass / res)))
        self.keys = keys

    def select(self, rows: np.ndarray) -> None:
        """Keep only these nodes of the result."""
        self.steps[-1] = tuple(matrix[rows] for matrix in self.steps[-1])
        self.keys = self.keys[rows]

    def __call__(self, field: np.ndarray) -> np.ndarray:
        """``<grad phi, V>`` on ``keys`` of the vector field ``(n, 3)``.

        ``(G x M x M) V_x + (M x G x M) V_y + (M x M x G) V_z``.
        """
        out = 0.0
        for component in range(3):
            values = field[:, component]
            for axis, (grad, mass) in enumerate(self.steps):
                values = (grad if axis == component else mass) @ values
            out = out + values
        return out


class _RightHandSide:
    """:func:`repsr.psr._right_hand_side` as matrices.

    The divergence of the normal field of the samples, on the active nodes of
    every depth, is a linear function of the normals: the operations (splats,
    projections on the hat functions, restrictions and refinements between
    depths) depend only on the positions of the samples, and are sparse
    matrices built once.
    """

    def __init__(self, problem: "_Problem") -> None:
        depth, positions, level = \
            problem.finest, problem.samples, problem.level
        top = np.maximum(np.ceil(level).astype(np.int64), 0)
        frac = np.where(top > 0, 1 - (top - level), 1.0)
        index = np.arange(len(positions))
        active = [lv.dep.keys for lv in problem.levels]
        self.sizes = [len(keys) for keys in active]

        # every sample is splatted at its two nearest depths
        cells, self.splat = [], []
        for d in range(depth + 1):
            here, above = top == d, top == d + 1
            keys, matrix = _splat_matrix(
                np.concatenate([positions[here], positions[above]]),
                np.concatenate([frac[here], 1 - frac[above]]),
                np.concatenate([index[here], index[above]]),
                len(positions), d)
            cells.append(keys)
            self.splat.append(matrix)

        # the splats of the depth and of the finer ones (restricted)
        self.own = [None] * (depth + 1)
        self.finer = [None] * (depth + 1)
        self.select = [None] * (depth + 1)
        for d in range(depth, -1, -1):
            self.own[d] = _Divergence(cells[d], 1 << d)
            if d == depth:
                keys = self.own[d].keys
            else:
                restricted, matrices = _restriction(keys, 1 << d)
                keys = _unique(np.concatenate(
                    [self.own[d].keys, restricted]))
                self.finer[d] = (
                    matrices, np.searchsorted(keys, self.own[d].keys),
                    np.searchsorted(keys, restricted), len(keys))
            node = _lookup(active[d], keys)
            self.select[d] = np.flatnonzero(node >= 0), node[node >= 0]

        # the splats of the coarser depths (refined depth by depth)
        self.coarser = [None] * (depth + 1)
        shifts, weights = _REFINE
        keys = cells[0]
        for d in range(1, depth + 1):
            r = 1 << d
            keep = None
            if d > problem.full_depth:
                keep = np.flatnonzero(_lookup(problem.feed[d], keys) >= 0)
                keys = keys[keep]
            keys = _encode(_decode(keys, r // 2 + 1), r + 1)
            refined = _Divergence(keys, r, refine=True)
            node = _lookup(active[d], refined.keys)
            refined.select(np.flatnonzero(node >= 0))
            entry = [keep, refined, node[node >= 0], None]
            if d < depth:
                matrices = []
                for axis in range(3):
                    keys, matrix = _convolution(
                        keys, r + 1, axis, shifts=shifts, size=r, refine=True)
                    matrices.append(matrix(weights))
                merged = _unique(np.concatenate([keys, cells[d]]))
                entry[3] = (matrices, np.searchsorted(merged, keys),
                            np.searchsorted(merged, cells[d]), len(merged))
                keys = merged
            self.coarser[d] = entry

    def __call__(self, inward: np.ndarray) -> list:
        """``<grad phi, V>`` on the active nodes of every depth.

        For the inward normals (times the areas) of the samples.
        """
        depth = len(self.splat) - 1
        fields = [matrix @ inward for matrix in self.splat]
        rhs = [None] * (depth + 1)
        values = None
        for d in range(depth, -1, -1):
            own = self.own[d](fields[d])
            if d == depth:
                values = own
            else:
                matrices, to_own, to_finer, size = self.finer[d]
                for matrix in matrices:
                    values = matrix @ values
                merged = np.zeros(size)
                merged[to_own] = own
                merged[to_finer] += values
                values = merged
            rows, nodes = self.select[d]
            rhs[d] = np.zeros(self.sizes[d])
            rhs[d][nodes] = values[rows]
        field = fields[0]
        for d in range(1, depth + 1):
            keep, refined, nodes, refine = self.coarser[d]
            if keep is not None:
                field = field[keep]
            rhs[d][nodes] += refined(field)
            if refine is not None:
                matrices, to_field, to_splat, size = refine
                for matrix in matrices:
                    field = matrix @ field
                merged = np.zeros((size, 3))
                merged[to_field] = field
                merged[to_splat] += fields[d]
                field = merged
        return rhs


class _Level:
    """The linear system of one depth, which does not depend on the normals.

    The stiffness + screening matrix on the active nodes, the stiffness between
    the active nodes and the other nodes of their ring, the screening points
    and the interpolation of the coarser solution; and the current solution.
    """

    def __init__(
        self, dep: _Depth, ring: np.ndarray, coarser: "_Level | None",
        points: np.ndarray, weights: np.ndarray,
    ) -> None:
        res, keys = dep.res, dep.keys
        n = len(keys)
        nodes = _decode(keys, res + 1)
        self.in_ring = _lookup(ring, keys)
        active = -np.ones(len(ring), dtype=np.int64)
        active[self.in_ring] = np.arange(n)
        self.dep, self.total = dep, _Depth(dep.depth, ring)

        # Stiffness rows over the ring (as in repsr.psr._solve_depth).
        cols = np.empty((n, len(_OFFSETS)), dtype=np.int64)
        vals = np.empty((n, len(_OFFSETS)))
        edge = np.flatnonzero(np.any((nodes == 0) | (nodes == res), axis=1))
        for o, offset in enumerate(_OFFSETS):
            if offset[2] == -1:
                middle = _lookup(ring, keys + _encode(offset, res + 1) + 1)
            k = np.full(n, _stiffness(np.ones((1, 3)), offset, res)[0])
            k[edge] = _stiffness(nodes[edge], offset, res)
            nb = nodes[edge] + offset
            k[edge[np.any((nb < 0) | (nb > res), axis=1)]] = 0
            cols[:, o] = np.where(k != 0, middle + offset[2], -1)
            vals[:, o] = k
        inner = np.where(cols >= 0, active[np.maximum(cols, 0)], -1)
        stiffness = _rows(inner, vals, (n, n))
        # stiffness towards the ring nodes that are not active
        self.outer = _rows(np.where(inner < 0, cols, -1), vals,
                           (n, len(ring)))

        # Screening matrix (the hats of removed boundary nodes are zero).
        corners, values = _basis(points, res)
        idx = _lookup(keys, corners)
        pair = (idx[:, :, None] >= 0) & (idx[:, None, :] >= 0)
        self.screening = sps.coo_matrix((
            (weights[:, None, None] * values[:, :, None] *
             values[:, None, :])[pair],
            (np.broadcast_to(idx[:, :, None], pair.shape)[pair],
             np.broadcast_to(idx[:, None, :], pair.shape)[pair])),
            shape=(n, n)).tocsr()
        self.screen = idx, values, weights
        self.matrix = (stiffness + self.screening).tocsr()
        diag = self.matrix.diagonal()
        self.precond = sps.diags(1.0 / np.where(diag > 0, diag, 1.0))

        # The coarser solution, trilinear on the coarser grid near its
        # active nodes, interpolated at the ring and the screening points.
        self.coarser = coarser
        if coarser is not None:
            self.from_coarser = coarser.interpolation(
                _decode(ring, res + 1) / res)
            self.points_from_coarser = coarser.interpolation(points)
        self.x = np.zeros(n)

    def interpolation(self, x: np.ndarray) -> sps.csr_matrix:
        """Sparse matrix evaluating the solution up to this depth at ``x``.

        Exact where the corners of the cells of ``x`` are in the ring.
        """
        idx, values = _basis(x, self.dep.res)
        idx = _lookup(self.total.keys, idx)
        # a check of this code, not of the input: it always holds
        inside = np.all(idx >= 0)
        assert inside, "points outside the ring of the depth"  # noqa: S101
        return sps.csr_matrix(
            (values.ravel(), idx.ravel(), np.arange(0, idx.size + 1, 8)),
            shape=(len(x), len(self.total.keys)))

    def solve(
        self, divergence: np.ndarray, cg_tol: float, cg_iters: int,
    ) -> None:
        """Solve for this depth, starting from the previous solution.

        Given the divergence of the normal field on its active nodes and the
        coarser solution (already solved).
        """
        n = len(self.dep.keys)
        if self.coarser is None:
            chi_ring, chi_points = np.zeros(len(self.total.keys)), 0.0
        else:
            chi_ring = self.from_coarser @ self.coarser.total.coeffs
            chi_points = self.points_from_coarser @ self.coarser.total.coeffs

        # gradient term of the coarser solution: -K chi (ring columns)
        chi_active = chi_ring[self.in_ring]
        rhs = -(self.matrix @ chi_active - self.screening @ chi_active)
        rhs -= self.outer @ chi_ring
        rhs += divergence
        idx, values, weights = self.screen
        target = (weights * (0.5 - chi_points))[:, None] * values
        rhs += np.bincount(idx[idx >= 0], target[idx >= 0], minlength=n)

        if n:
            self.x, _ = cg(self.matrix, rhs, x0=self.x, rtol=cg_tol,
                           maxiter=cg_iters, M=self.precond)
        self.dep.coeffs = self.x
        self.total.coeffs = chi_ring
        self.total.coeffs[self.in_ring] += self.x


class _Problem:
    """The systems of all the depths, for some points.

    Everything of :func:`repsr.psr.poisson_reconstruction` that depends only on
    the point positions.
    """

    # the options of poisson_reconstruction
    def __init__(  # noqa: PLR0913
        self, points: np.ndarray, *, depth: int, full_depth: int,
        samples_per_node: float, point_weight: float, scale: float,
        k_area: int, boundary: Boundary = "dirichlet",
        fewer_cells: bool = False,
    ) -> None:
        if boundary not in ("dirichlet", "neumann"):
            error_message = f"Unknown boundary: {boundary}"
            raise ValueError(error_message)
        low, high = points.min(0), points.max(0)
        self.size = (high - low).max() * scale
        self.origin = (low + high) / 2 - self.size / 2
        x = (points - self.origin) / self.size

        tree = cKDTree(x)
        k = min(k_area, len(x) - 1)
        area = np.pi * tree.query(x, k + 1, workers=-1)[0][:, -1] ** 2 / k \
            if k > 0 else np.ones(len(x))

        # samples: the points merged per finest cell
        res = 1 << depth
        cells = np.clip(np.floor(x * res).astype(np.int64), 0, res - 1)
        _, self.group = np.unique(_encode(cells, res), return_inverse=True)
        self.count = np.bincount(self.group).astype(np.float64)
        self.samples = np.stack(
            [np.bincount(self.group, x[:, i]) for i in range(3)], 1) / \
            self.count[:, None]
        self.area = samples_per_node * np.bincount(self.group, area)
        self.screen = point_weight * samples_per_node * area.mean()
        self.level = np.clip(
            -np.log(np.maximum(self.area / self.count, 1e-99)) / np.log(4),
            0, depth)
        top = np.maximum(np.ceil(self.level).astype(np.int64), 0)
        self.finest = max(int(top.max()), 1)
        self.full_depth = min(max(full_depth, 1), self.finest)

        # Active nodes of every depth (as repsr.psr).
        self.regions, self.feed, self.levels = [], [], []
        for d in range(self.finest + 1):
            r = 1 << d
            region, feed, node_keys = _active(
                self.samples, top, d, self.full_depth, fewer_cells=fewer_cells)
            self.regions.append(region)
            self.feed.append(feed)
            ring = node_keys if d <= self.full_depth else \
                _dilate(_decode(node_keys, r + 1), r + 1, range(-1, 2))
            if boundary == "dirichlet":   # no hat on the domain boundary
                nodes = _decode(node_keys, r + 1)
                node_keys = node_keys[np.all((nodes > 0) & (nodes < r), 1)]
            centroid, weight = _gather(
                self.samples, self.count, r,
                region if d > self.full_depth else None)
            self.levels.append(_Level(
                _Depth(d, node_keys), ring, self.levels[-1] if d else None,
                centroid, self.screen * r * weight))
        self.right_hand_side = _RightHandSide(self)
        # the indicator function: up to the full depth, and the finer ones
        self.solved = [self.levels[self.full_depth].total] + \
            [lv.dep for lv in self.levels[self.full_depth + 1:]]
        self.at_samples = [
            _evaluation(dep, self.samples) for dep in self.solved]
        self.octree = _leaves(
            [lv.total.keys for lv in self.levels], self.regions,
            self.full_depth)

    def reconstruct(
        self, normals: np.ndarray, cg_tol: float, cg_iters: int,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Screened PSR of the samples with outward ``normals``.

        Returns the vertices (unit cube coordinates) and triangles.
        """
        divergence = self.right_hand_side(-normals * self.area[:, None])
        for level, values in zip(self.levels, divergence, strict=True):
            level.solve(values, cg_tol, cg_iters)
        self.iso = np.average(sum(
            matrix @ dep.coeffs
            for matrix, dep in zip(self.at_samples, self.solved, strict=True)),
            weights=self.count)
        return _extract([lv.total for lv in self.levels], self.octree,
                        self.iso)

    def inside_out(self) -> bool:
        """Whether the last reconstruction is inside out.

        Its indicator function is above the iso-value at the corners of the
        domain (Neumann boundary conditions leave the global sign of the
        normals free).
        """
        corners = _CORNERS.astype(np.float64)
        return _evaluate(self.solved, corners).mean() > self.iso

    def mesh(
        self, vertices: np.ndarray, triangles: np.ndarray,
    ) -> o3d.geometry.TriangleMesh:
        """Open3D mesh in the input coordinates."""
        return o3d.geometry.TriangleMesh(
            o3d.utility.Vector3dVector(vertices * self.size + self.origin),
            # Open3D stores int32; int64 is over 100 times slower to convert
            o3d.utility.Vector3iVector(triangles.astype(np.int32)))


def _update_normals(
    normals: np.ndarray, surface: tuple[np.ndarray, np.ndarray],
    tree: cKDTree, k: int, *, weighted: bool,
) -> np.ndarray:
    """IPSR normal update, from the vertices and triangles of the ``surface``.

    Every face adds its area-weighted normal (divided by the distance when
    ``weighted``) to its ``k`` nearest samples. A sample keeps its normal when
    it gets no vote, or votes which cancel out.
    """
    vertices, triangles = surface
    tri = vertices[triangles]
    face_normals = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    # with most of the samples, the votes of all the sides cancel out
    k = min(k, max(tree.n // 2, 1))
    distances, neighbors = tree.query(tri.mean(1), k, workers=-1)
    distances, neighbors = distances.reshape(len(tri), k), \
        neighbors.reshape(len(tri), k)
    scale = 1.0 / (distances + 1e-6) if weighted else np.ones_like(distances)
    # as floats: bincount returns integers when there is no face
    new = np.stack([np.bincount(
        neighbors.ravel(), (scale * face_normals[:, None, i]).ravel(),
        len(normals)) for i in range(3)], 1).astype(np.float64)
    # the normals of a small closed piece of surface around a noisy sample sum
    # to zero: what is left is rounding, not a direction
    total = np.bincount(
        neighbors.ravel(),
        (scale * np.linalg.norm(face_normals, axis=1)[:, None]).ravel(),
        len(normals))
    unchanged = np.linalg.norm(new, axis=1) <= 1e-9 * total
    new[unchanged] = normals[unchanged]
    return new / np.linalg.norm(new, axis=1, keepdims=True)


def _limit_depth(
    x: np.ndarray, noise: float | None, depth: int, scale: float, *,
    closed: bool,
) -> tuple[float, int, int]:
    """Noise of the points ``x``, and the depths which it allows.

    The noise is estimated when it is None. Returns it, the depth of the
    iterations, whose cells are at least 1.6 times as wide as the noise, and
    the depth of the final mesh, one more; both at most ``depth``.
    """
    if noise is None:
        noise = estimate_noise(x, closed=closed)
    final_depth = depth
    if noise > 0:
        cells = np.ptp(x, axis=0).max() * scale / (1.6 * noise)
        limit = max(int(np.log2(cells)), 1)
        depth, final_depth = min(depth, limit), min(depth, limit + 1)
    return noise, depth, final_depth


def _official_reconstruction(
    x: np.ndarray, normals: np.ndarray, depth: int, scale: float,
    point_weight: float,
) -> o3d.geometry.TriangleMesh:
    """Reconstruction of Open3D, which is the one of PoissonRecon."""
    cloud = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(x))
    cloud.normals = o3d.utility.Vector3dVector(normals)
    return o3d.geometry.TriangleMesh.create_from_point_cloud_poisson(
        cloud, depth=depth, scale=scale, point_weight=point_weight)[0]


# every option of the method is a parameter, given by its name
def fused_iterative_reconstruction(  # noqa: PLR0913
    points: o3d.geometry.PointCloud,
    *,
    max_iter: int = 60,
    depth: int = 10,
    k_neighbors: int = 10,
    threshold: float = 0.175,
    init_method: InitMethod = "visibility",
    weighted: bool = False,
    point_weight: float = 10.0,
    final_point_weight: float | None = None,
    boundary: Boundary = "dirichlet",
    scale: float = 1.1,
    seed: int | None = None,
    noise: float | None = None,
    keep_outliers: bool = False,
    watertight: bool = False,
    full_depth: int = 5,
    samples_per_node: float = 1.5,
    k_area: int = 16,
    cg_tol: float = 1e-3,
    cg_iters: int = 100,
    stop_fraction: float = 0.01,
    fewer_cells: bool = False,
) -> tuple[list[o3d.geometry.TriangleMesh], list[np.ndarray]]:
    """Do fused iterative Poisson surface reconstruction.

    The loop of iPSR is fused into the Python PSR solver.

    Parameters
    ----------
    points : o3d.geometry.PointCloud
        Input point cloud (normals are not used)
    max_iter : int, optional
        Maximum number of iterations, by default 60 (few clouds need more
        than 15)
    depth : int, optional
        Maximum octree depth, by default 10 (sparse regions stop earlier)
    k_neighbors : int, optional
        Number of samples every face votes for, by default 10
    threshold : float, optional
        The loop stops when the average of the largest normal changes (see
        ``stop_fraction``) is below it, by default 0.175 (as iPSR; a smaller
        one costs more iterations for the same result, and is never reached on
        noisy points)
    init_method : {"random", "estimate", "heuristic", "visibility"}, optional
        Initial normals, by default "visibility" (the one of iPSR: about the
        same result as from random ones, in fewer iterations, and the same
        at every run). For open surfaces, see ``boundary``
    weighted : bool, optional
        Divide the face normals by their distance to the samples
    point_weight : float, optional
        Screening weight, by default 10 (as iPSR)
    final_point_weight : float, optional
        Screening weight of the final reconstruction only, by default None
        (``point_weight``, but at most 2 for noisy points, see ``noise``). A
        lower one gives a smoother and more accurate surface from the same
        normals of noisy points (iPSR, section 6.2); on clean points it loses
        detail. The systems are built a second time for it
    boundary : {"dirichlet", "neumann"}, optional
        Boundary condition of the indicator function on the domain, by
        default "dirichlet" (zero, as iPSR: the outside is outside); with
        "neumann" (as Open3D) the sign of the normals is free
        and fixed at the end, and the surface is open where it reaches the
        border: for open surfaces which span the points, e.g. a terrain.
        Start from ``init_method="estimate"`` then: the visibility normals
        of a surface which is seen from both sides say nothing
    scale : float, optional
        Ratio between the reconstruction cube and the bounding box of the
        points, by default 1.1
    seed : int, optional
        Seed of the random and heuristic initial normals, by default None
        (not reproducible)
    noise : float, optional
        Standard deviation of the noise of the points, in their unit, by
        default None (:func:`repsr.utility.estimate_noise`, one value for
        the whole cloud). The cells of the iterations are at least 1.6 times
        as wide, and the final mesh is reconstructed one depth finer. With 0,
        only ``depth`` and the density of the points limit the depth
    keep_outliers : bool, optional
        Use all the points, by default False: the ones which are not on the
        surface (:func:`repsr.utility.find_outliers`) are left out, and take
        the normal of the nearest other point
    watertight : bool, optional
        Reconstruct the last mesh with Open3D (the official PoissonRecon)
        from the final normals and the points which are not outliers, by
        default False: about half the triangles, but the mesh can be open on
        the border of the domain and have edges with more than two triangles
        (without it, the mesh is always closed with the "dirichlet" boundary)
    full_depth, samples_per_node, k_area, cg_tol, cg_iters : optional
        Parameters of :func:`repsr.psr.poisson_reconstruction`
    stop_fraction : float, optional
        Part of the samples, the ones whose normals change the most, over
        which the stopping rule averages, by default 0.01 (1%). With a larger
        one the loop stops earlier: the 0.001 of iPSR is slower with about
        the same result, much larger ones often stop too early
    fewer_cells : bool, optional
        Parameter of :func:`repsr.psr.poisson_reconstruction`

    Returns
    -------
    tuple[list[o3d.geometry.TriangleMesh], list[np.ndarray]]
        The mesh of every iteration (the last one is reconstructed with the
        final normals) and the normals of the input points used for it

    """
    if not 0 < stop_fraction <= 1:
        error_message = f"stop_fraction not in (0, 1]: {stop_fraction}"
        raise ValueError(error_message)
    x = np.asarray(points.points, dtype=np.float64)
    outliers = np.zeros(len(x), dtype=bool) if keep_outliers else \
        find_outliers(x)
    # the point of the others from which every point takes its normal
    used = np.cumsum(~outliers) - 1
    used[outliers] = cKDTree(x[~outliers]).query(x[outliers])[1]
    x = x[~outliers]

    noise, depth, final_depth = _limit_depth(
        x, noise, depth, scale, closed=boundary == "dirichlet")
    if final_point_weight is None:
        final_point_weight = min(point_weight, 2.0) if noise > 0 \
            else point_weight

    systems = partial(
        _Problem, x, full_depth=full_depth, samples_per_node=samples_per_node,
        scale=scale, k_area=k_area, boundary=boundary, fewer_cells=fewer_cells)
    problem = systems(depth=depth, point_weight=point_weight)
    tree = cKDTree(problem.samples)
    cloud = o3d.geometry.PointCloud(
        o3d.utility.Vector3dVector(problem.samples))
    normals = initial_normal(cloud, method=init_method, seed=seed,
                             most=max(20000, len(problem.samples) // 10))

    found = f"depth {problem.finest}"
    if noise > 0:
        found += f", noise {noise:.2g}"
    if outliers.any():
        found += f", {outliers.sum()} outliers"
    meshes, normals_out = [], []
    for _ in tqdm.trange(max_iter, desc=found):
        surface = problem.reconstruct(normals, cg_tol, cg_iters)
        meshes.append(problem.mesh(*surface))
        normals_out.append(normals[problem.group][used])
        new = _update_normals(
            normals, surface, tree, k_neighbors, weighted=weighted)
        change = np.linalg.norm(new - normals, axis=1)
        top = np.sort(change)[-int(np.ceil(len(change) * stop_fraction)):]
        normals = new
        if top.mean() < threshold:
            break

    # final reconstruction with the final normals (iPSR, Algorithm 1)
    if not watertight and \
            (final_point_weight, final_depth) != (point_weight, depth):
        # the systems of another screening or depth
        normals = normals[problem.group]
        problem = None   # the systems of the iterations are freed first
        problem = systems(depth=final_depth, point_weight=final_point_weight)
        # the points of a cell have the same normal, also in finer cells
        first = np.zeros(len(problem.samples), dtype=np.int64)
        first[problem.group] = np.arange(len(x))
        normals = normals[first]
    vertices, triangles = problem.reconstruct(normals, cg_tol, cg_iters)
    if problem.inside_out():
        normals, triangles = -normals, triangles[:, ::-1]
    mesh = problem.mesh(vertices, triangles)
    normals = normals[problem.group]
    normals_out.append(normals[used])
    if watertight:   # the same normals, the official reconstruction
        problem = None   # the systems are freed first
        mesh = _official_reconstruction(
            x, normals, final_depth, scale, final_point_weight)
    meshes.append(mesh)
    return meshes, normals_out


class Fused(IPSR):
    """iPSR fused into the NumPy Poisson solver."""

    function = staticmethod(fused_iterative_reconstruction)

    @classmethod
    def parser_handler(cls, parser: argparse.ArgumentParser) -> None:
        """Add the arguments of the fused iPSR."""
        super().parser_handler(parser)
        parser.add_argument(
            "--noise",
            type=float, default=cls.default("noise"),
            help="Standard deviation of the noise of the points, in their "
            "unit; it limits the depth of the iterations and the screening "
            "of the final mesh, 0 for no limit (default: estimated from the "
            "points)",
        )
        parser.add_argument(
            "--keep-outliers",
            action="store_true", default=cls.default("keep_outliers"),
            help="Use all the points; by default, the ones which are far "
            "from the others and not on a surface are left out",
        )
        parser.add_argument(
            "--watertight",
            action="store_true", default=cls.default("watertight"),
            help="Reconstruct the final mesh with Open3D (the official "
            "PoissonRecon) from the final normals: half the triangles, but "
            "it can be open (the default mesh is closed, except with "
            "--boundary neumann)",
        )
