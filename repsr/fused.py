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
  samples and their density, the octree, the linear systems, the matrices
  which splat the normals, and the KD-trees. (Once more for the final mesh,
  when it has another depth or screening weight.) An iteration calculates the
  right-hand sides for its normals, re-solves with conjugate gradients
  started from the previous solution, extracts the surface and updates the
  normals.
* As iPSR, the indicator function vanishes on the domain boundary
  (Dirichlet) by default, which fixes the global sign of the normals.
* The points which are not on the surface are left out, and the noise of the
  others limits the depth of the iterations: in cells smaller than the noise
  the surface follows the noise, and its normals are wrong.

The discretisation is the one of :func:`repsr.psr.poisson_reconstruction`
(the same code), and the normal update is the one of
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
from functools import partial

import numpy as np
import open3d as o3d
import tqdm
from scipy.spatial import cKDTree

from repsr._solver import number
from repsr.bricks import in_blocks
from repsr.ipsr import IPSR
from repsr.psr import _Problem, _rows, _to_cube
from repsr.utility import (
    Boundary,
    InitMethod,
    estimate_noise,
    find_outliers,
    has_light_noise,
    initial_normal,
)


def _mesh(
    problem: _Problem, vertices: np.ndarray, triangles: np.ndarray,
) -> o3d.geometry.TriangleMesh:
    """Open3D mesh in the input coordinates."""
    return o3d.geometry.TriangleMesh(
        o3d.utility.Vector3dVector(vertices * problem.size + problem.origin),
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

    def block(b: slice) -> tuple[np.ndarray, np.ndarray]:
        tri = vertices[triangles[b]]
        return tri.mean(1), \
            np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    centres, face_normals = map(np.concatenate, zip(
        *in_blocks(block, len(triangles), 1 << 13), strict=True))
    # with a larger part of the samples, the votes of several sides mix
    k = min(k, max(tree.n // 16, 1))
    distances, neighbors = (
        a.reshape(-1, k) for a in tree.query(centres, k, workers=-1))
    scale = 1.0 / (distances + 1e-6) if weighted else np.ones_like(distances)
    votes = _rows(neighbors, scale, len(normals)).T
    new = votes @ face_normals
    # the normals of a small closed piece of surface around a noisy sample sum
    # to zero: what is left is rounding, not a direction
    total = votes @ np.linalg.norm(face_normals, axis=1)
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
    elif not 0 <= noise < np.inf:
        error_message = f"noise not a number of at least 0: {noise}"
        raise ValueError(error_message)
    final_depth = depth
    if noise > 0:
        cells = np.ptp(x, axis=0).max() * scale / (1.6 * noise)
        limit = max(int(np.log2(cells)), 1)
        depth, final_depth = min(depth, limit), min(depth, limit + 1)
    return noise, depth, final_depth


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
    full_depth: int = 5,
    samples_per_node: float = 1.5,
    k_area: int = 16,
    cg_tol: float = 1e-3,
    cg_iters: int = 100,
    stop_fraction: float = 0.01,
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
        Number of samples every face votes for, by default 10 (at most a
        sixteenth of them)
    threshold : float, optional
        The loop stops when the average of the largest normal changes (see
        ``stop_fraction``) is below it, by default 0.175 (as iPSR; a smaller
        one costs more iterations for about the same result, and may never be
        reached on noisy points)
    init_method : {"random", "estimate", "heuristic", "visibility"}, optional
        Initial normals, by default "visibility" (the one of iPSR: about the
        same result as from random ones, in fewer iterations, and the same
        at every run). For open surfaces, see ``boundary``
    weighted : bool, optional
        Divide the face normals by their distance to the samples, by default
        False (as iPSR)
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
        points, at least 1, by default 1.1
    seed : int, optional
        Seed of the random and heuristic initial normals, by default None
        (not reproducible)
    noise : float, optional
        Standard deviation of the noise of the points, in their unit, by
        default None (:func:`repsr.utility.estimate_noise`, one value for
        the whole cloud). The cells of the iterations are at least 1.6 times
        as wide, and the final mesh is reconstructed one depth finer. Without
        it, noise which is smaller than the distance between the points
        (:func:`repsr.utility.has_light_noise`) only lowers the screening
        weight of the final mesh, in clouds of at least 10,000 points. With 0,
        only ``depth`` and the density of the points limit the depth
    keep_outliers : bool, optional
        Use all the points, by default False: the ones which are not on the
        surface (:func:`repsr.utility.find_outliers`) are left out, and take
        the normal of the nearest other point
    full_depth, samples_per_node, k_area, cg_tol, cg_iters : optional
        Parameters of :func:`repsr.psr.poisson_reconstruction`
    stop_fraction : float, optional
        Part of the samples, the ones whose normals change the most, over
        which the stopping rule averages, by default 0.01 (1%). With a larger
        one the loop stops earlier: the 0.001 of iPSR is slower with about
        the same result, much larger ones often stop too early

    Returns
    -------
    tuple[list[o3d.geometry.TriangleMesh], list[np.ndarray]]
        The mesh of every iteration (the last one is reconstructed with the
        final normals: with about half as many triangles, or, for noisy
        points, one depth finer and with more of them) and the normals of the
        input points used for it

    Raises
    ------
    ValueError
        When ``scale``, ``stop_fraction``, ``noise``, ``init_method`` or
        ``boundary`` is none of the values above, when ``depth`` is below 0,
        when a point is not finite, or when all the points are at one place

    """
    if not 0 < stop_fraction <= 1:
        error_message = f"stop_fraction not in (0, 1]: {stop_fraction}"
        raise ValueError(error_message)
    x = np.asarray(points.points, dtype=np.float64)
    _to_cube(x, scale)   # an error if there is none, before all the rest
    outliers = np.zeros(len(x), dtype=bool) if keep_outliers else \
        find_outliers(x)
    # the point of the others from which every point takes its normal
    used = np.cumsum(~outliers) - 1
    used[outliers] = cKDTree(x[~outliers]).query(x[outliers])[1]
    x = x[~outliers]

    given = noise is not None
    noise, depth, final_depth = _limit_depth(
        x, noise, depth, scale, closed=boundary == "dirichlet")

    systems = partial(
        _Problem, x, full_depth=full_depth, samples_per_node=samples_per_node,
        scale=scale, k_area=k_area, boundary=boundary)
    problem = systems(depth=depth, point_weight=point_weight)
    tree = cKDTree(problem.samples)
    cloud = o3d.geometry.PointCloud(
        o3d.utility.Vector3dVector(problem.samples))
    normals = initial_normal(cloud, method=init_method, seed=seed,
                             most=max(20000, len(problem.samples) // 10))
    if final_point_weight is None:
        # The detail of a small cloud looks like light noise, and where cells
        # hold several points, light noise is averaged out.
        few, several = 10000, 2
        noisy = noise > 0 or (
            not given and len(x) >= few and problem.count.mean() < several
            and has_light_noise(problem.samples, normals))
        final_point_weight = min(point_weight, 2.0) if noisy else point_weight

    found = f"depth {problem.finest}"
    if noise > 0:
        found += f", noise {noise:.2g}"
    if outliers.any():
        found += f", {outliers.sum()} outliers"
    meshes, normals_out = [], []
    for _ in tqdm.trange(max_iter, desc=found):
        surface = problem.surface(
            problem.solve(normals, cg_tol, cg_iters), fewer_triangles=False)
        meshes.append(_mesh(problem, *surface))
        normals_out.append(normals[problem.group][used])
        new = _update_normals(
            normals, surface, tree, k_neighbors, weighted=weighted)
        change = np.linalg.norm(new - normals, axis=1)
        top = np.sort(change)[-int(np.ceil(len(change) * stop_fraction)):]
        normals = new
        if top.mean() < threshold:
            break

    # final reconstruction with the final normals (iPSR, Algorithm 1)
    if (final_point_weight, final_depth) != (point_weight, depth):
        # the systems of another screening or depth
        normals = normals[problem.group]
        problem = None   # the systems of the iterations are freed first
        problem = systems(depth=final_depth, point_weight=final_point_weight)
        # the points of a cell have the same normal, also in finer cells
        first = np.zeros(len(problem.samples), dtype=np.int64)
        first[problem.group] = np.arange(len(x))
        normals = normals[first]
    vertices, triangles = problem.surface(
        problem.solve(normals, cg_tol, cg_iters), fewer_triangles=True)
    if problem.inside_out:
        normals, triangles = -normals, triangles[:, ::-1]
    meshes.append(_mesh(problem, vertices, triangles))
    normals_out.append(normals[problem.group][used])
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
            type=number(float, 0), default=cls.default("noise"),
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
