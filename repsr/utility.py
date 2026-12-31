# Copyright (c) 2024-2026 Amin Darabi
# SPDX-License-Identifier: BSD-2-Clause
#
# This project started as a course project (IFT6113, Université de Montréal,
# Fall 2024) and has been developed further since then.
"""Utility functions for the project.

Functions:
----------
- initial_normal(points: o3d.geometry.PointCloud, \
method: InitMethod = "random", seed=None, most=None) -> np.ndarray:
    Estimates initial normals for an unoriented point cloud using various \
methods.
- find_outliers(positions: np.ndarray, neighbors: int = 32) -> np.ndarray:
    Points which are not on the surface.
- estimate_noise(positions: np.ndarray, *, closed: bool = True, \
neighbors: int = 20, samples: int = 3000) -> float:
    Standard deviation of the noise of the points.
- has_light_noise(positions: np.ndarray, normals: np.ndarray, \
neighbors: int = 16, samples: int = 1500) -> bool:
    Whether there is noise smaller than the distance between the points.
- calculate_triangle_centroids(mesh: o3d.geometry.TriangleMesh) -> np.ndarray:
    Calculates the centroid of each triangle in the mesh.
- calculate_surfaces_normals(mesh: o3d.geometry.TriangleMesh) -> np.ndarray:
    Calculates the normal of each triangle in the mesh, times twice its area.
- normals_point_inward(points: np.ndarray, normals: np.ndarray, \
k: int = 16) -> bool:
    Whether the normals of the points of a closed surface point inward.
- signed_volume(vertices: np.ndarray, triangles: np.ndarray) -> float:
    Signed volume enclosed by a triangle mesh.
- in_threads(function: Callable, items: Sequence) -> list:
    Results of a function for some items, in threads.

Dependencies:
-------------
- numpy
- scipy
- open3d

"""

import os
from collections.abc import Callable, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from functools import cache
from itertools import product
from typing import Literal

import numpy as np
import open3d as o3d
import scipy as sp

# The values of these options, in the functions and in the commands
Boundary = Literal["dirichlet", "neumann"]
InitMethod = Literal["random", "estimate", "heuristic", "visibility"]

# The size of a cloud has to be below it: ipsr squares the areas of triangles
LARGEST = 1e75

# 16 threads are not faster than 8 on a processor with 8 cores. This number
# has nothing to do with the side of a brick, which is also 8
_THREADS = min(os.cpu_count() or 1, 8)


@cache
def _pool() -> ThreadPoolExecutor:
    return ThreadPoolExecutor(_THREADS)


if hasattr(os, "register_at_fork"):   # a copy of the process has no threads
    os.register_at_fork(after_in_child=_pool.cache_clear)


def _start(function: Callable, item: object) -> Future:
    """Call the function in a thread; right here when the program is ending."""
    try:
        return _pool().submit(function, item)
    except RuntimeError as error:
        # A pool takes no new work after the end of the main thread. With any
        # other error, e.g. no new thread, it has the work and could still do
        # it: twice, with this call
        if "cannot schedule" not in str(error):
            raise
        future = Future()
        future.set_result(function(item))
        return future


def in_threads(function: Callable, items: Sequence) -> list:
    """Results of ``function`` for all the ``items``, in threads.

    It helps where the time is spent in NumPy or SciPy: most of their calls
    use only one core, and release the GIL.
    The ``function`` must not call this one again: all the threads could wait
    for each other.
    """
    if _THREADS == 1 or len(items) == 1:
        return [function(item) for item in items]
    futures = [_start(function, item) for item in items]
    return [future.result() for future in futures]


def initial_normal(
        points: o3d.geometry.PointCloud,
        method: InitMethod = "random",
        seed: int | np.random.Generator | None = None,
        most: int | None = None,
) -> np.ndarray:
    """Estimate initial normals for an unoriented point cloud.

    The point cloud is not modified, and its normals (if any) are not used.

    Parameters
    ----------
    points : o3d.geometry.PointCloud
        Unoriented point cloud
    method : {"random", "estimate", "heuristic", "visibility"}, optional
        Method to estimate normals, by default "random"

        - random: uniform on the sphere
        - estimate: unoriented normals of the local planes (Open3D)
        - heuristic: towards the nearest of a few random points of the
          bounding box (locally consistent, not an orientation)
        - visibility: as iPSR, the average direction towards the viewpoints
          (out of 26 around the points) which see the point, by hidden point
          removal [Katz et al. 2007]; a point seen from none takes the normal
          of the nearest point which is seen
    seed : int | np.random.Generator, optional
        Seed of the random and heuristic methods, by default None (not
        reproducible)
    most : int, optional
        Compute the visibility normals of at most this number of points
        (a random part, always the same); the others take the normal of the
        nearest one. By default None, all the points

    Returns
    -------
    np.ndarray
        Normal vectors for each point in the point cloud

    Raises
    ------
    ValueError
        When the ``method`` is unknown

    """
    rng = np.random.default_rng(seed)
    positions = np.asarray(points.points)

    if method == "random":
        normals = rng.normal(size=(len(positions), 3))
        return normals / np.linalg.norm(normals, axis=1)[:, None]
    if method == "estimate":
        # a cloud without normals: Open3D aligns the estimated normals with
        # the existing ones, which would leak the orientation of the input.
        # Centred: its covariances are inaccurate far from the origin
        cloud = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(
            positions - positions.mean(0)))
        cloud.estimate_normals()
        return -np.asarray(cloud.normals)
    if method == "visibility":
        return _visibility_normal(positions, most=most)
    if method != "heuristic":
        error_message = f"Unknown initialization method: {method}"
        raise ValueError(error_message)

    star_points = rng.random((np.sqrt(len(positions)).astype(int), 3))
    star_points = star_points * (positions.max(0) - positions.min(0)) + \
        positions.min(0)
    kd_tree = sp.spatial.KDTree(star_points)
    normals = star_points[kd_tree.query(positions)[1]] - positions
    normals[~normals.any(1)] = [1, 0, 0]   # a point at its star

    return normals / np.linalg.norm(normals, axis=1)[:, None]


def _visibility_normal(
        positions: np.ndarray,
        radius: float = 100.0,
        most: int | None = None,
) -> np.ndarray:
    """Visibility based initial normals of iPSR.

    The points are scaled into a unit cube; the 26 viewpoints are the
    corners, the face centres and the edge midpoints of the concentric cube
    with edge length three. The normal of a point is the average direction
    towards the viewpoints from which it is visible (hidden point removal
    with the given radius of the spherical projection). A point which is
    visible from none takes the normal of the nearest point which is visible
    (``[1, 0, 0]`` if no point is): on noisy points most of them are hidden
    behind others, and one direction for all of them points inward on one
    side of the shape. ``most``: see :func:`initial_normal`.
    """
    if most is not None and len(positions) > most:
        some = np.random.default_rng(0).permutation(len(positions))[:most]
        nearest = sp.spatial.KDTree(positions[some]).query(
            positions, workers=-1,
        )[1]
        return _visibility_normal(positions[some], radius)[nearest]
    low, high = positions.min(0), positions.max(0)
    unit = (positions - (low + high) / 2) / max((high - low).max(), 1e-12)

    def seen_from(
            view: tuple[float, ...],
    ) -> tuple[np.ndarray | slice, np.ndarray]:
        """Points which are visible from there, and their directions to it."""
        rays = view - unit
        distances = np.linalg.norm(rays, axis=1, keepdims=True)
        rays /= distances
        # reflected in a large sphere around the view, the visible points are
        # on the convex hull of all of them and the view
        reflected = np.append(
            rays * (distances - 2 * radius), np.zeros((1, 3)), axis=0)
        try:
            hull = sp.spatial.ConvexHull(reflected).vertices
        except sp.spatial.QhullError:   # a few points, or a plane
            return slice(None), rays
        visible = hull[hull < len(unit)]
        return visible, rays[visible]

    normals = np.zeros_like(unit)
    views = [view for view in product([-1.5, 0.0, 1.5], repeat=3) if any(view)]
    for visible, rays in in_threads(seen_from, views):
        normals[visible] += rays

    tiny = 1e-9   # no view, or views which cancel out
    hidden = np.linalg.norm(normals, axis=1) < tiny
    if hidden.all():
        normals[:] = [1.0, 0.0, 0.0]
    elif hidden.any():
        seen = np.flatnonzero(~hidden)
        nearest = sp.spatial.KDTree(unit[seen]).query(
            unit[hidden], workers=-1,
        )[1]
        normals[hidden] = normals[seen[nearest]]

    return normals / np.linalg.norm(normals, axis=1)[:, None]


def find_outliers(positions: np.ndarray, neighbors: int = 32) -> np.ndarray:
    """Points which are not on the surface.

    The candidates are the points which are far from their neighbours, compared
    with the other points. They can also be on a part of the surface which is
    sampled less densely. So a candidate is an outlier when it is alone, far
    from all its neighbours, or when the candidates around it fill a volume, by
    two measures. The number of neighbours within a radius r grows as r^D, and
    the mean of log(r_8 / r_j) over the 7 nearest ones is 1 / D on average
    (Levina and Bickel): 1 / 2 on a surface and 1 / 3 in a volume. And the
    neighbours in a volume are not close to a plane or to a line: neither the
    nearest ones, as they are on a curved part of the surface, nor all of them,
    as they are on a noisy part.

    Parameters
    ----------
    positions : np.ndarray
        ``(n, 3)`` points
    neighbors : int, optional
        Number of neighbours whose shape is measured, by default 32. The
        measures are averages over 4 times as many candidates

    Returns
    -------
    np.ndarray
        ``(n,)`` booleans

    """
    found = np.zeros(len(positions), dtype=bool)
    if len(positions) <= neighbors:
        return found
    tree = sp.spatial.KDTree(positions)
    distances = tree.query(positions, 9, workers=-1)[0]
    if not distances[:, 1].all():   # copies of a point count once
        different, copy = np.unique(positions, axis=0, return_inverse=True)
        if len(different) < len(positions):
            return find_outliers(different, neighbors)[copy.ravel()]
    spacing = distances[:, -1]
    found = spacing > 3 * np.median(spacing)
    if not found.any():
        return found
    # 1 / D; the distance to nearly the same point is about 0
    growth = -np.log(np.maximum(
        distances[found, 1:-1] / spacing[found, None], 0.01)).mean(1)

    points = positions[found]
    around = positions[tree.query(points, neighbors + 1, workers=-1)[1]]
    others = around[:, 1:]
    center = others.mean(1, keepdims=True)
    alone = np.sum((points - center[:, 0]) ** 2, 1) > \
        5 * np.mean(np.sum((others - center) ** 2, 2), 1)

    def thickness(around: np.ndarray) -> np.ndarray:
        # of the neighbours, against their (smaller) width
        around = around - around.mean(1, keepdims=True)
        spread = np.linalg.eigvalsh(around.transpose(0, 2, 1) @ around)
        return np.divide(
            spread[:, 0], spread[:, 1], out=np.zeros(len(spread)),
            where=spread[:, 1] > 0)

    nearby = sp.spatial.KDTree(points).query(
        points, np.arange(min(4 * neighbors + 1, len(points))) + 1,
        workers=-1)[1]
    # between a surface and a volume; the nearest ones are flatter
    volume, thick_nearest, thick = 0.4, 0.28, 0.45
    found[found] = alone | (
        (growth[nearby].mean(1) < volume) &
        (thickness(around[:, :9])[nearby].mean(1) > thick_nearest) &
        (thickness(around)[nearby].mean(1) > thick))
    return found


def estimate_noise(
        positions: np.ndarray,
        *,
        closed: bool = True,
        neighbors: int = 20,
        samples: int = 3000,
) -> float:
    """Estimate the standard deviation of the noise of the points.

    Around a point of a surface, the number of neighbours within a radius r
    grows as r^2; inside a layer of noise, as r^3. For Gaussian noise of
    standard deviation s on a plane, the heights of two points differ by
    N(0, 2 s^2), so the number of neighbours is proportional to the mean of
    max(r^2 - z^2, 0) for z ~ N(0, 2 s^2): within r there are between 4 (no
    noise) and 8 times as many as within r / 2, and the ratio gives s / r.
    The curvature of the surface matters little in a small ball. On a closed
    surface, when there seems to be noise, the neighbours are counted again,
    only the ones whose visibility normal agrees with that of the point: the
    two sides of a thin wall are not one layer of noise. When these show no
    noise, there are three cases. A first result above the limit for a thin
    wall (below) is the distance of its two sides: there is no noise. In a
    small cloud the balls are large: if the neighbourhoods are thinner than in
    a layer of noise, there is less noise than such balls can tell. They find
    1.1 to 2 times too much, so below 10,000 points the first result is
    divided by 1.4. Else it stays: an open surface is seen from both sides.

    The shape of the neighbourhoods tells two other cases. Points close to the
    plane of their nearest neighbours have no noise, whatever their pattern
    (the lines of a scan change the numbers above). And when the heights over
    the plane of more neighbours are in two groups, the two sides of a thin
    wall, the noise is at most a quarter of the distance of the groups, or 0
    when the first result is above that and one side alone shows none.

    Parameters
    ----------
    positions : np.ndarray
        ``(n, 3)`` points
    closed : bool, optional
        Whether the surface is closed, by default True. The visibility
        normals of an open one, which is seen from both sides, say little:
        all the neighbours count
    neighbors : int, optional
        Number of neighbours in the smallest ball, by default 20, at least
        12: with fewer, a layer of noise can look like a surface
    samples : int, optional
        Number of points around which neighbours are counted, by default 3000

    Returns
    -------
    float
        Standard deviation of the noise, in the unit of the points; 0 when
        the points look like a surface in the smallest ball: there is no
        noise, or less than about 0.75 times the distance between the points

    """
    fewest = 12
    if neighbors < fewest:
        error_message = f"neighbors below {fewest}: {neighbors}"
        raise ValueError(error_message)
    positions = np.asarray(positions, dtype=np.float64)
    # without copies, in the same order
    positions = positions[np.sort(
        np.unique(positions, axis=0, return_index=True)[1])]
    if len(positions) <= neighbors:
        return 0.0
    order = np.random.default_rng(0).permutation(len(positions))
    # thickness of the neighbourhoods: 0 for a plane, over 0.5 in a layer
    thin, thick = 0.35, 0.47
    thickness = _neighborhoods(positions[order], 9)[0]
    if thickness < thin:
        return 0.0
    tree = sp.spatial.KDTree(positions)
    probe = order[:samples]
    distances = tree.query(positions[probe], neighbors + 1)[0]
    # 0.32 for random points on a surface, 0.45 in a volume, 0.71 on a grid;
    # in between when they keep a distance: a cloud which was thinned
    volume, grid = 0.5, 0.69
    even = volume < np.median(distances[:, 1] / distances[:, 8]) < grid
    most = np.inf
    for part in (1, 2, 4, 8):   # neighbours farther and farther away
        flat, wall = _neighborhoods(positions[order[::part]], 32, even=even)
        if flat < thin:
            break
        if wall > 0:
            most = wall / 4
            break

    start = distances[:, -1]
    # not the radius of a few sparse points
    start = min(start.mean(), 1.5 * np.median(start))
    noise = _noise_of_layer(tree, probe, start, neighbors)
    if closed and noise > 0:
        seen = _noise_of_side(tree, probe, start, neighbors)
        few = 10000
        # the first result can also be the distance of two sides, not noise
        if seen > 0 or noise > most:
            noise = seen
        elif thickness < thick and len(positions) < few:
            noise /= 1.4   # less than balls of this size can tell
    return float(min(noise, most))


def has_light_noise(
        positions: np.ndarray,
        normals: np.ndarray,
        neighbors: int = 16,
        samples: int = 1500,
) -> bool:
    """Whether there is noise smaller than the distance between the points.

    :func:`estimate_noise` often does not find it, because such points still
    look like a surface. But not like a smooth one: a quadric which is fitted
    to a point and its nearest neighbours leaves about the noise.

    Parameters
    ----------
    positions : np.ndarray
        ``(n, 3)`` points, without outliers
    normals : np.ndarray
        ``(n, 3)`` unit normals. Only neighbours with similar normals count,
        not the other side of a thin wall. So the two sides need opposite
        ones: those at the end of the iterations, not the first ones. No
        noise is found when fewer than half of the patches have enough of
        them: the detail of the shape is as fine as the points
    neighbors : int, optional
        Number of points in a patch, by default 16
    samples : int, optional
        Number of patches, by default 1500

    Returns
    -------
    bool
        True when more than 10% of the width of a patch (the root mean square
        distance of its points from their centre) is left, in three quarters
        of the patches. This is noise of about 0.2 times the distance between
        the points, but the detail of a sparse cloud can look the same

    """
    if len(positions) < neighbors:
        return False
    probe = np.random.default_rng(0).permutation(len(positions))[:samples]
    near = sp.spatial.KDTree(positions).query(
        positions[probe], neighbors, workers=-1)[1]
    same = 0.5   # cosine of two normals, not over an edge or through a wall
    used = np.einsum("ijk,ik->ij", normals[near], normals[probe]) > same
    enough = used.sum(1) >= 0.75 * neighbors
    half = 0.5
    if enough.mean() < half:
        return False
    # 1 for the neighbours which count, 0 for the others
    near, used = near[enough], used[enough].astype(np.float64)
    count = used.sum(1)[:, None]

    around = positions[near] - positions[near[:, :1]]
    around -= (np.einsum("ij,ijk->ik", used, around) / count)[:, None]
    around *= used[..., None]
    # the heights over the plane of a patch, and the two other coordinates
    axes = np.linalg.eigh(around.transpose(0, 2, 1) @ around)[1]
    z, u, v = np.moveaxis(around @ axes, -1, 0)
    width = np.sqrt(np.sum(u * u + v * v, 1, keepdims=True) / count)
    z, u, v = (a / np.maximum(width, 1e-300) for a in (z, u, v))
    quadric = np.stack([used, u, v, u * u, u * v, v * v], 2)
    left = z[..., None] - quadric @ (np.linalg.pinv(quadric) @ z[..., None])
    noise = np.sqrt(np.sum(left ** 2, (1, 2)) / (count[:, 0] - 6))
    # Noise is in all the patches. Fine detail, or a thin wall whose two sides
    # have the same normals by mistake, is only in a part of them.
    light, part = 0.1, 0.25
    return bool(np.quantile(noise, part) > light)


def _count_neighbors(
        tree: sp.spatial.KDTree,
        probe: np.ndarray,
        r: float,
        normals: np.ndarray | None,
) -> tuple[float, float]:
    """Mean numbers of neighbours within r and r / 2 of the points ``probe``.

    Only the ones on the same side if there are normals.
    """
    points = tree.data[probe]
    # at most about two million neighbours
    points = points[:max(int(2e6 / tree.query_ball_point(
        points[:100], r, return_length=True).mean()), 100)]
    pairs = sp.spatial.KDTree(points).sparse_distance_matrix(
        tree, r, output_type="ndarray")
    counted = pairs["v"] > 0   # not the point itself
    if normals is not None:
        counted &= np.einsum(
            "ij,ij->i", normals[probe[pairs["i"]]], normals[pairs["j"]]) > 0
    near = pairs["v"] <= r / 2
    return counted.sum() / len(points), (counted & near).sum() / len(points)


def _noise_of_layer(
        tree: sp.spatial.KDTree,
        probe: np.ndarray,
        r: float,
        neighbors: int,
        normals: np.ndarray | None = None,
) -> float:
    """Noise of the points, from their numbers of neighbours in two balls.

    See :func:`estimate_noise`: 0 for a surface. The radius ``r`` grows until
    the larger ball has enough ``neighbors`` of the points ``probe``.
    """
    def expected(a: np.ndarray) -> np.ndarray:
        # number of neighbours within r = a sqrt(2) s, up to a factor
        return (a * a - 1) * sp.special.erf(a / np.sqrt(2)) + \
            a * np.sqrt(2 / np.pi) * np.exp(-a * a / 2)

    size = np.linalg.norm(np.ptp(tree.data, axis=0))
    far, near = _count_neighbors(tree, probe, r, normals)
    while far < neighbors and 0 < r < size:
        r *= 1.2
        far, near = _count_neighbors(tree, probe, r, normals)
    # counting the point itself: the points of a regular scan keep a
    # distance, which makes the ratio of a few neighbours too large
    layer = 4.7   # 4 on a surface, 8 in a volume
    if far < neighbors or (far + 1) / (near + 1) < layer:
        return 0.0
    while far > 6.2 * near:   # too small a ball to tell
        r *= np.sqrt(2)
        far, near = _count_neighbors(tree, probe, r, normals)
    a = np.geomspace(0.1, 100, 1000)
    return r / np.sqrt(2) / np.interp(
        -far / near, -expected(a) / expected(a / 2), a)


def _noise_of_side(
        tree: sp.spatial.KDTree, probe: np.ndarray, r: float, neighbors: int,
) -> float:
    """Noise of a closed surface: the neighbours on the same side count.

    The visibility normals are those of a part of the points, as the initial
    normals of fused. On a thin wall, the nearest one of these can be on the
    other side: when there seems to be no noise, those of all the points.
    """
    positions = tree.data
    part = max(20000, len(positions) // 10)
    noise = _noise_of_layer(
        tree, probe, r, neighbors, _visibility_normal(positions, most=part))
    if noise == 0 and len(positions) > part:
        noise = _noise_of_layer(
            tree, probe, r, neighbors, _visibility_normal(positions))
    return noise


def _neighborhoods(
        positions: np.ndarray,
        neighbors: int,
        *,
        even: bool = False,
        samples: int = 3000,
) -> tuple[float, float]:
    """Thickness of the neighbourhoods of the points, and of a thin wall.

    The first one is against their width (0 for a plane, more than 0.5 inside
    a layer of noise), the second one is the distance between the two sides
    when the points are those of a thin wall, or 0.

    For two sides at a distance D with noise s, the heights over the plane
    have the moments m2 = D^2 / 4 + s^2 and 3 m2^2 - m4 = D^4 / 8, which is 0
    for one layer of Gaussian noise. Points which are spaced evenly (``even``)
    also fill a layer of noise evenly, which is closer to two sides. For these,
    there must be fewer points halfway between the sides than on them.
    """
    near = sp.spatial.KDTree(positions).query(
        positions[:samples], min(neighbors, len(positions)))[1]
    around = positions[near]
    around = around - around.mean(1, keepdims=True)
    spread, axes = np.linalg.eigh(around.transpose(0, 2, 1) @ around)
    flat = np.median(np.sqrt(np.maximum(spread[:, 0], 0) / np.maximum(
        spread[:, 1:].mean(1), 1e-300)))
    heights = np.einsum("ijk,ik->ij", around, axes[:, :, 0])
    squares = heights ** 2
    square, m4 = np.mean(squares.mean(1) ** 2), np.mean(squares ** 2)
    if m4 >= 2.5 * square:
        return float(flat), 0.0
    if even:
        # from the point itself, against the distance of two sides
        apart = np.abs(heights[:, 1:] - heights[:, :1]) / np.maximum(
            2 * np.sqrt(squares.mean(1, keepdims=True)), 1e-300)
        near, _, half, _, far = np.histogram(
            apart, (0, 0.2, 0.35, 0.65, 0.8, 1.2))[0]
        if half / 0.15 >= near / 0.2 + far / 0.4:
            return float(flat), 0.0
    return float(flat), float(2 * ((3 * square - m4) / 2) ** 0.25)


def calculate_triangle_centroids(
    mesh: o3d.geometry.TriangleMesh,
) -> np.ndarray:
    """Calculate the centroid of each triangle in the mesh.

    Parameters
    ----------
    mesh : o3d.geometry.TriangleMesh
        Input triangle mesh

    Returns
    -------
    np.ndarray
        Centroids of each triangle in the mesh

    """
    vertices = np.asarray(mesh.vertices)
    triangles = np.asarray(mesh.triangles)

    return (
        vertices[triangles[:, 0]] +
        vertices[triangles[:, 1]] +
        vertices[triangles[:, 2]]
    ) / 3


def calculate_surfaces_normals(
    mesh: o3d.geometry.TriangleMesh,
) -> np.ndarray:
    """Calculate the normal of each triangle, times twice its area.

    Parameters
    ----------
    mesh : o3d.geometry.TriangleMesh
        Input triangle mesh

    Returns
    -------
    np.ndarray
        Normal of each triangle in the mesh. Its length is twice the area of
        the triangle, not one

    """
    vertices = np.asarray(mesh.vertices)
    triangles = np.asarray(mesh.triangles)

    return np.cross(
        vertices[triangles[:, 1]] - vertices[triangles[:, 0]],
        vertices[triangles[:, 2]] - vertices[triangles[:, 0]],
    )


def normals_point_inward(
    points: np.ndarray,
    normals: np.ndarray,
    k: int = 16,
) -> bool:
    """Whether the normals of the points of a closed surface point inward.

    The sum of ``area * normal . (point - centre)`` is three times the signed
    volume of a closed surface, whatever the centre, and negative when the
    normals point inward. On an open surface it depends on the centre: the
    answer is only yes when it is negative for every centre in the bounding
    box: not for most terrains, but for a valley with upward normals.

    Parameters
    ----------
    points : np.ndarray
        ``(n, 3)`` point positions
    normals : np.ndarray
        ``(n, 3)`` normals (need not be unit length; the ones which are not
        finite are left out)
    k : int, optional
        Neighbours used for the area of each point, by default 16

    Returns
    -------
    bool
        True when most of the surface has inward normals

    """
    points, normals = np.asarray(points), np.asarray(normals)
    length = np.linalg.norm(normals, axis=1)
    finite = np.isfinite(length) & (length > 0)
    points, normals = points[finite], normals[finite] / length[finite, None]
    # the area of a point is the squared distance to its neighbours: 0 for one
    # with many copies, and a few outliers would outweigh the whole surface
    points, different = np.unique(points, axis=0, return_index=True)
    surface = ~find_outliers(points)
    points, normals = points[surface], normals[different[surface]]
    if len(points) == 0:
        return False
    low, high = points.min(0), points.max(0)
    tree = sp.spatial.KDTree(points)
    k = min(k + 1, len(points))
    area = tree.query(points, [k], workers=-1)[0] ** 2
    # some outliers can be left: none counts more than 10 usual points
    area = np.minimum(area, 10 * np.median(area))
    centred = points - (low + high) / 2
    volume = (area * normals * centred).sum()
    # the most it changes when the centre moves to a corner of the box
    margin = np.abs((area * normals).sum(0)) @ (high - low) / 2
    return bool(volume + margin < 0)


def signed_volume(
    vertices: np.ndarray,
    triangles: np.ndarray,
) -> float:
    """Signed volume enclosed by a triangle mesh.

    Parameters
    ----------
    vertices : np.ndarray
        ``(v, 3)`` vertex positions
    triangles : np.ndarray
        ``(f, 3)`` vertex indices of the triangles

    Returns
    -------
    float
        Volume of the mesh, positive when the triangles are oriented
        outward and negative when the mesh is inside out

    """
    vertices = np.asarray(vertices, dtype=np.float64)
    triangles = np.asarray(triangles)
    if len(triangles) == 0:
        return 0.0
    corners = (vertices - vertices.mean(0))[triangles]

    return float(np.einsum(
        "ij,ij->i", corners[:, 0], np.cross(corners[:, 1], corners[:, 2]),
    ).sum() / 6)
