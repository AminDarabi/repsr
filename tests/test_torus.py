# Copyright (c) 2024-2026 Amin Darabi
# SPDX-License-Identifier: BSD-2-Clause
#
# This project started as a course project (IFT6113, Université de Montréal,
# Fall 2024) and has been developed further since then.
"""Regression tests on an analytic torus, whose surface and normals are known.

Run with ``python -m unittest discover -s tests`` (or with pytest).
"""

# written for unittest, which comes with Python: pytest is not needed
# ruff: noqa: PT009, PT027

import unittest
from unittest import mock

import numpy as np
import open3d as o3d
from scipy.spatial import KDTree

import repsr
from repsr.fused import _Problem, _update_normals
from repsr.psr import (
    _CORNERS,
    _decode,
    _Depth,
    _divergence,
    _encode,
    _solve_depth,
    _surface,
)
from repsr.utility import (
    estimate_noise,
    find_outliers,
    normals_point_inward,
    signed_volume,
)

MAJOR, MINOR = 1.0, 0.4
DIAGONAL = float(np.linalg.norm([2 * (MAJOR + MINOR)] * 2 + [2 * MINOR]))
VOLUME = 2 * np.pi ** 2 * MAJOR * MINOR ** 2


def torus(n: int, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Sample the torus, uniformly in area, with its outward normals."""
    rng = np.random.default_rng(seed)
    u, v, w = rng.random((3, 8 * n))
    u, v = 2 * np.pi * u, 2 * np.pi * v
    keep = w < (MAJOR + MINOR * np.cos(v)) / (MAJOR + MINOR)
    u, v = u[keep][:n], v[keep][:n]
    normals = np.stack(
        [np.cos(v) * np.cos(u), np.cos(v) * np.sin(u), np.sin(v)], 1)
    centers = np.stack(
        [MAJOR * np.cos(u), MAJOR * np.sin(u), np.zeros_like(u)], 1)
    return centers + MINOR * normals, normals


def uneven_torus(n: int) -> tuple[np.ndarray, np.ndarray]:
    """Sample the torus, with a dense part: leaves of several depths."""
    points, normals = torus(n)
    dense, truth = torus(8000, seed=1)
    side = 0.7
    part = dense[:, 0] > side
    return (np.concatenate([points, dense[part]]),
            np.concatenate([normals, truth[part]]))


def hollow(
    points: np.ndarray, normals: np.ndarray, width: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """Move a part of the points inward: the two sides of a wall."""
    share = 0.43
    inside = rng.random(len(points)) < share
    return points - width * inside[:, None] * normals


def cloud(
    points: np.ndarray, normals: np.ndarray | None = None,
) -> o3d.geometry.PointCloud:
    """Open3D point cloud of the points (and normals)."""
    out = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(points))
    if normals is not None:
        out.normals = o3d.utility.Vector3dVector(normals)
    return out


def surface_error(mesh: o3d.geometry.TriangleMesh) -> float:
    """Mean distance of the mesh to the torus, over the bounding diagonal."""
    x = np.asarray(mesh.sample_points_uniformly(20000).points)
    ring = np.sqrt(x[:, 0] ** 2 + x[:, 1] ** 2) - MAJOR
    return float(np.abs(
        np.sqrt(ring ** 2 + x[:, 2] ** 2) - MINOR).mean() / DIAGONAL)


def outward(normals: np.ndarray, truth: np.ndarray) -> float:
    """Share of the normals on the side of the true ones."""
    return float((np.einsum("ij,ij->i", normals, truth) > 0).mean())


def systems(points: np.ndarray, **options: object) -> _Problem:
    """Build the systems of the fused solver, as ``psr`` by default."""
    return _Problem(points, **{
        "full_depth": 5, "samples_per_node": 1.5, "scale": 1.1, "k_area": 16,
        **options})


class TorusTest(unittest.TestCase):
    """The reconstructions of a torus of 4000 points."""

    @classmethod
    def setUpClass(cls) -> None:
        """Sample the torus."""
        cls.points, cls.truth = torus(4000)

    def check(
        self, meshes: list[o3d.geometry.TriangleMesh],
        normals: list[np.ndarray], error: float = 1e-3,
    ) -> None:
        """Check that the result is correctly oriented and accurate."""
        self.assertEqual(len(meshes), len(normals))
        self.assertGreater(outward(normals[-1], self.truth), 0.99)
        mesh = meshes[-1]
        self.assertGreater(signed_volume(mesh.vertices, mesh.triangles), 0)
        self.assertLess(surface_error(mesh), error)

    def test_poisson_with_exact_normals(self) -> None:
        """The surface and the volume of the torus."""
        vertices, triangles, _ = repsr.poisson_reconstruction(
            self.points, self.truth, depth=7, point_weight=10.0)
        mesh = o3d.geometry.TriangleMesh(
            o3d.utility.Vector3dVector(vertices),
            o3d.utility.Vector3iVector(triangles))
        self.assertLess(surface_error(mesh), 5e-4)
        self.assertAlmostEqual(
            signed_volume(vertices, triangles) / VOLUME, 1.0, delta=0.01)

    def test_poisson_without_screening(self) -> None:
        """The border of the domain matters most there.

        The only thing which fixes the surface is that the right-hand side sums
        to zero.
        """
        for n in (1000, 4000):
            for boundary in ("neumann", "dirichlet"):
                with self.subTest(n=n, boundary=boundary):
                    points, truth = torus(n)
                    vertices, triangles, _ = repsr.poisson_reconstruction(
                        points, truth, point_weight=0.0, boundary=boundary)
                    self.assertAlmostEqual(signed_volume(
                        vertices, triangles) / VOLUME, 1.0, delta=0.03)

    def test_fewer_cells(self) -> None:
        """About the same surface, from fewer nodes at the finest depth."""
        nodes = {}

        def count(dep: _Depth, *args: object, **options: object) -> _Depth:
            nodes.setdefault(fewer, []).append(len(dep.keys))
            return _solve_depth(dep, *args, **options)

        for fewer in (False, True):
            with mock.patch("repsr.psr._solve_depth", side_effect=count):
                vertices, triangles, _ = repsr.poisson_reconstruction(
                    self.points, self.truth, fewer_cells=fewer)
            self.assertAlmostEqual(signed_volume(
                vertices, triangles) / VOLUME, 1.0, delta=0.01)
        # only at the finest depth
        self.assertEqual(nodes[True][:-1], nodes[False][:-1])
        self.assertLess(nodes[True][-1], 0.8 * nodes[False][-1])
        problem = systems(self.points, depth=8, point_weight=2.0,
                          boundary="neumann", fewer_cells=True)
        self.assertEqual(
            [len(level.dep.keys) for level in problem.levels], nodes[True])
        # the option reaches the solvers
        for function, solver in (
                (repsr.iterative_poisson_reconstruction,
                 "repsr.ipsr.poisson_reconstruction"),
                (repsr.fused_iterative_reconstruction,
                 "repsr.fused._Problem")):
            with self.subTest(function=function.__name__), mock.patch(
                    solver, side_effect=InterruptedError) as called, \
                    self.assertRaises(InterruptedError):
                function(cloud(self.points), fewer_cells=True)
            self.assertTrue(called.call_args.kwargs["fewer_cells"])

    def test_densities(self) -> None:
        """They are the depth which fits the sampling.

        One depth below the median only where a half sphere is closed without
        points.
        """
        points = np.random.default_rng(0).normal(size=(6000, 3))
        points /= np.linalg.norm(points, axis=1, keepdims=True)
        points = points[points[:, 2] > 0]
        vertices, _, densities = repsr.poisson_reconstruction(
            points, points, boundary="neumann")
        above, below = 0.1, -0.2   # the border of the half sphere
        thin = densities < np.median(densities) - 1
        self.assertFalse(thin[vertices[:, 2] > above].any())
        self.assertGreater(thin[vertices[:, 2] < below].mean(), 0.99)
        cell = 1.5 * 2 * np.pi / len(points)   # the area of 1.5 samples
        size = 1.1 * np.ptp(points, axis=0).max()
        self.assertAlmostEqual(
            np.median(densities), np.log2(size / np.sqrt(cell)), delta=0.1)
        self.assertIsNone(repsr.poisson_reconstruction(
            points, points, depth=4, densities=False)[2])

    def test_fused(self) -> None:
        """The default options: an accurate surface in a few iterations."""
        meshes, normals = repsr.fused_iterative_reconstruction(
            cloud(self.points))
        self.check(meshes, normals)
        self.assertLess(len(meshes), 25)

    def test_fused_from_random_normals(self) -> None:
        """The boundary fixes the outside: no need of good first normals."""
        for seed in (0, 1):
            with self.subTest(seed=seed):
                meshes, normals = repsr.fused_iterative_reconstruction(
                    cloud(self.points), init_method="random", seed=seed)
                self.check(meshes, normals)
                self.assertLess(len(meshes), 25)

    def test_fused_is_reproducible(self) -> None:
        """The default initial normals do not depend on a seed."""
        for options in ({}, {"init_method": "random", "seed": 3}):
            with self.subTest(options=options):
                first = repsr.fused_iterative_reconstruction(
                    cloud(self.points), **options)[1]
                second = repsr.fused_iterative_reconstruction(
                    cloud(self.points), **options)[1]
                self.assertEqual(len(first), len(second))
                np.testing.assert_allclose(first[-1], second[-1])

    def test_fused_watertight(self) -> None:
        """The last mesh of Open3D is closed: two triangles at every edge."""
        meshes, normals = repsr.fused_iterative_reconstruction(
            cloud(self.points), seed=0, watertight=True)
        self.check(meshes, normals)
        self.assertTrue(
            meshes[-1].is_edge_manifold(allow_boundary_edges=False))

    def test_final_point_weight(self) -> None:
        """Another screening for the last mesh only.

        The same iterations and normals, another final surface.
        """
        for function in (repsr.fused_iterative_reconstruction,
                         repsr.iterative_poisson_reconstruction):
            with self.subTest(function=function.__name__):
                results = [function(
                    cloud(self.points), max_iter=3, depth=7, seed=0,
                    final_point_weight=weight) for weight in (None, 10.0, 0.5)]
                vertices = [[np.asarray(mesh.vertices) for mesh in meshes]
                            for meshes, _ in results]
                default, same, other = vertices
                for normals in results[1:]:
                    np.testing.assert_allclose(
                        normals[1][-1], results[0][1][-1])
                # the weight of the iterations: nothing changes
                self.assertEqual(len(same), len(default))
                for mesh, twin in zip(default, same, strict=True):
                    np.testing.assert_allclose(twin, mesh)
                # another weight: only the last mesh changes
                self.assertEqual(len(other), len(default))
                for mesh, twin in zip(default[:-1], other[:-1], strict=True):
                    np.testing.assert_allclose(twin, mesh)
                self.assertGreater(len(other[-1]), 0)
                self.assertFalse(
                    other[-1].shape == default[-1].shape and
                    np.allclose(other[-1], default[-1]))

    def test_black_box(self) -> None:
        """The outside is outside, also from random normals.

        The function is zero on the border.
        """
        for seed in (0, 1, 2):
            with self.subTest(seed=seed):
                meshes, normals = repsr.iterative_poisson_reconstruction(
                    cloud(self.points), init_method="random", seed=seed)
                # the first normals are the initial ones
                np.testing.assert_allclose(
                    normals[0], repsr.initial_normal(
                        cloud(self.points), "random", seed))
                # stopped by the threshold, not by the 30 iterations
                self.assertLess(len(meshes), 20)
                self.check(meshes, normals)

    def test_black_box_visibility(self) -> None:
        """The default initial normals: converges in a few iterations."""
        meshes, normals = repsr.iterative_poisson_reconstruction(
            cloud(self.points))
        self.assertLess(len(meshes), 8)
        self.check(meshes, normals)

    def test_input_is_not_modified(self) -> None:
        """The points and the normals of the input stay the same."""
        for function in (repsr.iterative_poisson_reconstruction,
                         repsr.fused_iterative_reconstruction):
            with self.subTest(function=function.__name__):
                points = cloud(self.points, self.truth)
                function(points, max_iter=1, init_method="estimate", seed=0)
                np.testing.assert_array_equal(
                    np.asarray(points.points), self.points)
                np.testing.assert_array_equal(
                    np.asarray(points.normals), self.truth)

    def test_a_few_points(self) -> None:
        """Fewer points than neighbors, or without a convex hull.

        On a line or a plane there is none.
        """
        square = np.c_[self.points[:30, :2], np.zeros(30)]
        corners = np.array([[(c >> a) & 1 for a in range(3)]
                            for c in range(8)], dtype=float)
        for function in (repsr.iterative_poisson_reconstruction,
                         repsr.fused_iterative_reconstruction):
            for points in (self.points[:8], self.points[:4], corners, square,
                           square * [1, 0, 0]):
                with self.subTest(function=function.__name__, n=len(points)):
                    meshes, normals = function(
                        cloud(points), max_iter=2, depth=4, seed=0)
                    self.assertEqual(len(meshes), len(normals))
                    self.assertEqual(normals[-1].shape, points.shape)
                    self.assertTrue(np.isfinite(normals[-1]).all())
        # a normal update needs votes of one side: k = 10 of 8 points
        self.assertGreater(outward(repsr.fused_iterative_reconstruction(
            cloud(corners))[1][-1], corners - 0.5), 0.99)
        # a single depth, which is complete whatever ``full_depth``; at depth
        # 0 there would be no surface
        corner = np.eye(4)[:, :3]
        for options in ({}, {"full_depth": 0}, {"depth": 0}):
            with self.subTest(options=options):
                self.assertGreater(len(repsr.poisson_reconstruction(
                    corner, corner - 0.25, **options)[1]), 0)
                self.assertGreater(len(repsr.fused_iterative_reconstruction(
                    cloud(corner), max_iter=1, **options)[0][-1].triangles), 0)

    def test_fused_solver_equals_psr(self) -> None:
        """The same surface, from systems which are built once.

        Uneven sampling: several depths. Every point has its own cell at the
        maximum depth (``psr`` adds the normals of the points of a cell).
        """
        points, normals = uneven_torus(4000)
        for boundary in ("neumann", "dirichlet"):
            with self.subTest(boundary=boundary):
                vertices, triangles, _ = repsr.poisson_reconstruction(
                    points, normals, depth=14, point_weight=10.0,
                    cg_tol=1e-10, cg_iters=1000, boundary=boundary)
                problem = systems(
                    points, depth=14, point_weight=10.0, boundary=boundary)
                self.assertEqual(len(problem.count), len(points))
                samples = np.zeros_like(normals)
                samples[problem.group] = normals
                others, faces = problem.reconstruct(samples, 1e-10, 1000)
                np.testing.assert_array_equal(faces, triangles)
                np.testing.assert_allclose(
                    np.asarray(problem.mesh(others, faces).vertices),
                    vertices, atol=1e-6)

    def test_black_box_neumann(self) -> None:
        """The solver leaves the sign of the normals free: fixed at the end."""
        for seed in (0, 1, 2):
            with self.subTest(seed=seed):
                meshes, normals = repsr.iterative_poisson_reconstruction(
                    cloud(self.points), init_method="random", seed=seed,
                    boundary="neumann")
                self.assertLess(len(meshes), 31)
                self.check(meshes, normals)
        with self.assertRaises(ValueError):   # the option reaches the solver
            repsr.iterative_poisson_reconstruction(
                cloud(self.points), boundary="Neumann")

    def test_fused_neumann(self) -> None:
        """The sign of the normals is free there, and fixed at the end.

        Some of these runs end inside out.
        """
        for seed in (0, 1, 4, 6):
            with self.subTest(seed=seed):
                meshes, normals = repsr.fused_iterative_reconstruction(
                    cloud(self.points), init_method="random", seed=seed,
                    boundary="neumann")
                self.check(meshes, normals)

    def test_open_surface(self) -> None:
        """A terrain, which cuts the domain: open, and on one side.

        Turned and noisy, its visibility normals are a mix of both sides.
        """
        rng = np.random.default_rng(0)
        x, y = rng.uniform(-1, 1, (2, 1500))
        points = np.stack([x, y, 0.2 * (np.sin(5 * x) + np.cos(4 * y))], 1)
        truth = np.stack([-np.cos(5 * x), 0.8 * np.sin(4 * y),
                          np.ones_like(x)], 1)
        turn = np.linalg.qr(rng.normal(size=(3, 3)))[0]
        noisy = points @ turn + 0.02 * rng.normal(size=points.shape)
        for function in (repsr.iterative_poisson_reconstruction,
                         repsr.fused_iterative_reconstruction):
            for x, n in ((points, truth), (noisy, truth @ turn)):
                with self.subTest(function=function.__name__, turned=n[0, 2]):
                    meshes, normals = function(
                        cloud(x), init_method="estimate", boundary="neumann")
                    side = outward(normals[-1], n)
                    self.assertGreater(max(side, 1 - side), 0.98)
                    self.assertLess(len(meshes), 25)
                    self.assertFalse(
                        meshes[-1].is_edge_manifold(
                            allow_boundary_edges=False))
        with self.assertRaises(ValueError):
            repsr.fused_iterative_reconstruction(
                cloud(points), boundary="Neumann")


class NoiseTest(unittest.TestCase):
    """Noisy points and outliers, in the fused solver."""

    @classmethod
    def setUpClass(cls) -> None:
        """Sample the torus, add noise, and points anywhere around it."""
        rng = np.random.default_rng(0)
        cls.points, cls.truth = torus(10000)
        cls.noise = 0.05
        cls.noisy = cls.points + cls.noise * rng.normal(size=(10000, 3))
        cls.stray = rng.uniform(-1.5, 1.5, (1000, 3))

    def test_estimate_noise(self) -> None:
        """The noise which was added, and none for a surface."""
        moved = np.random.default_rng(1).normal(size=(10000, 3))
        for noise in (0.04, 0.06, 0.1):
            with self.subTest(noise=noise):
                self.assertAlmostEqual(estimate_noise(
                    self.points + noise * moved) / noise, 1.0, delta=0.12)
        whole = (1e6 * self.noisy).astype(np.int32)   # the squares overflow
        self.assertAlmostEqual(
            estimate_noise(whole) / (1e6 * self.noise), 1.0, delta=0.12)
        # no noise: a surface, a few points of it, and the lines of a scan
        angle, z = np.meshgrid(np.arange(0, 6.28, 0.05), np.arange(-1, 1, 0.2))
        lines = np.stack([np.cos(angle), np.sin(angle), z], 2).reshape(-1, 3)
        for points in (self.points, self.points[:500], self.points[:10],
                       lines):
            with self.subTest(n=len(points)):
                self.assertEqual(estimate_noise(points), 0.0)

    def test_estimate_noise_of_thin_walls(self) -> None:
        """At most a quarter of the distance of the two sides.

        For a flat wall which is thinner than twice the distance between its
        points, and for a hollow torus.
        """
        wall = np.random.default_rng(0).uniform(-1, 1, (4000, 3))
        wall[:, 2] = np.where(wall[:, 2] > 0, 0.02, -0.02)
        both = hollow(*torus(3000), 0.1, np.random.default_rng(0))
        for points, distance in ((wall, 0.04), (both, 0.1)):
            with self.subTest(distance=distance):
                self.assertLess(estimate_noise(points), 0.26 * distance)
        # a little thicker: no noise, because one side alone shows none
        wall[:, 2] *= 1.5
        self.assertEqual(estimate_noise(wall), 0.0)
        # with noise, the two sides only show in larger neighborhoods
        both = hollow(
            self.noisy, self.truth, 0.2, np.random.default_rng(0))
        noise = estimate_noise(both) / self.noise
        self.assertGreater(noise, 0.5)
        self.assertLess(noise, 1.1)
        # with more noise they look like one layer: only the visible side
        # counts
        rng = np.random.default_rng(0)
        both = hollow(*torus(20000), 0.25, rng)
        both += 0.08 * rng.normal(size=(20000, 3))
        self.assertAlmostEqual(estimate_noise(both) / 0.08, 1.0, delta=0.3)

    def test_estimate_noise_of_thinned_points(self) -> None:
        """One point per voxel: they fill a layer of noise evenly.

        This looks more like the two sides of a wall.
        """
        def thinned(points: np.ndarray, size: float) -> np.ndarray:
            return np.asarray(cloud(points).voxel_down_sample(size).points)

        rng = np.random.default_rng(0)
        points = torus(50000)[0]
        noisy = points + 0.05 * rng.normal(size=points.shape)
        self.assertAlmostEqual(
            estimate_noise(thinned(noisy, 0.05)) / 0.05, 1.2, delta=0.3)
        wall = rng.uniform(-1, 1, (60000, 3))
        wall[:, 2] = np.where(wall[:, 2] > 0, 0.025, -0.025)
        self.assertLess(estimate_noise(thinned(wall, 0.04)), 0.26 * 0.05)
        # the corners of the voxels, which are not parallel to the wall
        sin, cos = np.sin(0.4), np.cos(0.4)
        wall = wall @ [[cos, 0, sin], [0, 1, 0], [-sin, 0, cos]]
        corners = 0.04 * np.unique(np.floor(wall / 0.04), axis=0)
        self.assertLess(estimate_noise(corners), 0.26 * 0.05)

    def test_estimate_noise_of_open_surfaces(self) -> None:
        """They are seen from both sides."""
        rng = np.random.default_rng(0)
        points = np.c_[rng.uniform(-1, 1, (10000, 2)), np.zeros(10000)]
        points = points + 0.03 * rng.normal(size=points.shape)
        for closed in (False, True):
            with self.subTest(closed=closed):
                self.assertAlmostEqual(
                    estimate_noise(points, closed=closed) / 0.03, 1.0,
                    delta=0.12)
        with mock.patch("repsr.fused.estimate_noise",
                        return_value=0.0) as estimate:
            for boundary in ("neumann", "dirichlet"):
                repsr.fused_iterative_reconstruction(
                    cloud(points[:1000]), depth=4, max_iter=1,
                    boundary=boundary)
        self.assertEqual([call.kwargs for call in estimate.call_args_list],
                         [{"closed": False}, {"closed": True}])

    def test_estimate_noise_of_a_part(self) -> None:
        """Not hidden by copies of a point, or by a few sparse points."""
        ground = np.random.default_rng(1).uniform(-10, 10, (4000, 3))
        ground[:, 2] = -1.0
        for others in (np.zeros((500, 3)), np.zeros((12000, 3)), ground):
            with self.subTest(n=len(others)):
                self.assertAlmostEqual(estimate_noise(np.concatenate(
                    [self.noisy, others])) / self.noise, 1.0, delta=0.12)

    def test_find_outliers(self) -> None:
        """Most of the points around the torus, and nearly none on it."""
        points = np.concatenate([self.points, self.stray])
        outliers = find_outliers(points)
        self.assertLess(outliers[:10000].mean(), 0.001)
        self.assertGreater(outliers[10000:].mean(), 0.7)
        # copies of a point, more than the others: they are not the scale
        copies = np.concatenate([self.noisy, np.zeros((12000, 3))])
        self.assertLess(find_outliers(copies).mean(), 0.001)

    def test_sparse_parts_are_not_outliers(self) -> None:
        """Fewer points on one half (16 or 32 times), clean and with noise."""
        for seed, ratio, noise in ((0, 16, 0.0), (0, 16, 0.05), (2, 32, 0.1)):
            with self.subTest(ratio=ratio, noise=noise):
                points = torus(20000, seed)[0]
                sparse = points[:, 0] < 0
                keep = ~sparse | (np.arange(20000) % ratio == 0)
                points += noise * np.random.default_rng(seed).normal(
                    size=points.shape)
                self.assertLess(
                    find_outliers(points[keep])[sparse[keep]].mean(), 0.02)
        # scan lines, every second one with a five times larger step
        lines = [np.stack(np.broadcast_arrays(
            np.arange(-1, 1, step), 0.2 * i, 0.0), 1)
            for i, step in enumerate([0.01, 0.002] * 5)]
        lines = np.concatenate(lines)
        lines += 1e-5 * np.random.default_rng(1).normal(size=lines.shape)
        self.assertFalse(find_outliers(lines).any())
        # three scan lines around a ball: the 32 nearest points fill a volume,
        # but not the 8 nearest ones
        ball = []
        for height in (-0.15, 0.0, 0.15):
            radius = np.sqrt(0.25 ** 2 - height ** 2)
            angle = np.arange(0, 2 * np.pi, 0.1 / radius)
            ball.append(np.stack(np.broadcast_arrays(
                2 + radius * np.cos(angle), radius * np.sin(angle), height),
                1))
        ball = np.concatenate([self.points, *ball])
        self.assertFalse(find_outliers(ball)[len(self.points):].any())

    def test_single_points_are_outliers(self) -> None:
        """Points in front of a face, an edge and a corner of a cube."""
        rng = np.random.default_rng(0)
        cube = rng.uniform(-1, 1, (10000, 3))
        cube[np.arange(10000), rng.integers(0, 3, 10000)] = rng.choice(
            [-1.0, 1.0], 10000)
        far = np.array([[5.0, 0, 0], [-1.3, 1.3, 0], [6, 6, -6]])
        outliers = find_outliers(np.concatenate([cube, far]))
        self.assertTrue(outliers[-3:].all())
        self.assertFalse(outliers[:-3].any())
        # not a wire, nor a round bar with few points around which these fill
        # a volume
        along, angle = np.linspace(1, 3, 80), rng.uniform(0, 6.28, 80)
        for size in (0.0, 0.15):
            with self.subTest(size=size):
                bar = np.stack([along, size * np.cos(angle),
                                size * np.sin(angle)], 1)
                self.assertFalse(
                    find_outliers(np.concatenate([cube, bar])).any())

    def test_noise_limits_the_depth(self) -> None:
        """An accurate surface of noisy points, and a worse one without it."""
        meshes, normals = repsr.fused_iterative_reconstruction(
            cloud(self.noisy))
        self.assertGreater(outward(normals[-1], self.truth), 0.95)
        self.assertLess(surface_error(meshes[-1]), 5e-3)
        self.assertLess(len(meshes), 25)
        # without the limit: a worse surface
        other, _ = repsr.fused_iterative_reconstruction(
            cloud(self.noisy), noise=0.0, max_iter=10)
        self.assertGreater(
            surface_error(other[-1]), 1.5 * surface_error(meshes[-1]))

    def test_systems_of_noisy_points(self) -> None:
        """The depths and the screening weights of the systems.

        Those of the iterations, then those of the final mesh: one depth finer,
        and a weight of at most 2.
        """
        for options, expected in (
                ({}, [(5, 10.0), (6, 2.0)]),
                ({"point_weight": 1.0}, [(5, 1.0), (6, 1.0)]),
                ({"final_point_weight": 4.0}, [(5, 10.0), (6, 4.0)]),
                ({"boundary": "neumann"}, [(5, 10.0), (6, 2.0)]),
                ({"noise": 0.0}, [(10, 10.0)]),
                ({"watertight": True}, [(5, 10.0)])):
            with self.subTest(options=options), mock.patch(
                    "repsr.fused._Problem", wraps=_Problem) as problem, \
                    mock.patch.object(
                        o3d.geometry.TriangleMesh,
                        "create_from_point_cloud_poisson",
                        return_value=(o3d.geometry.TriangleMesh(), None),
                    ) as official:
                repsr.fused_iterative_reconstruction(
                    cloud(self.noisy), max_iter=1, **options)
                built = [call.kwargs for call in problem.call_args_list]
                self.assertEqual(
                    [(used["depth"], used["point_weight"]) for used in built],
                    expected)
                self.assertEqual({used["boundary"] for used in built},
                                 {options.get("boundary", "dirichlet")})
                self.assertEqual(
                    [(call.kwargs["depth"], call.kwargs["point_weight"])
                     for call in official.call_args_list],
                    [(6, 2.0)] if "watertight" in options else [])

    def test_outliers_are_left_out(self) -> None:
        """They do not change the surface, and get normals too."""
        points = cloud(np.concatenate([self.points, self.stray]))
        meshes, normals = repsr.fused_iterative_reconstruction(points)
        self.assertEqual({len(n) for n in normals}, {11000})
        self.assertGreater(outward(normals[-1][:10000], self.truth), 0.99)
        # they take the normal of the nearest other point
        x = np.asarray(points.points)
        left_out = find_outliers(x)
        nearest = KDTree(x[~left_out]).query(x[left_out])[1]
        np.testing.assert_array_equal(
            normals[-1][left_out], normals[-1][~left_out][nearest])
        mesh = meshes[-1]
        volume = signed_volume(mesh.vertices, mesh.triangles) / VOLUME
        self.assertAlmostEqual(volume, 1.0, delta=0.05)
        mesh = repsr.fused_iterative_reconstruction(
            points, keep_outliers=True, max_iter=5)[0][-1]
        volume = signed_volume(mesh.vertices, mesh.triangles) / VOLUME
        self.assertNotAlmostEqual(volume, 1.0, delta=0.05)

    def test_stop_fraction(self) -> None:
        """The part of the changes whose mean stops the loop.

        It stops at the first update where the mean of this part, the largest
        changes, is below the threshold.
        """
        for function in (repsr.iterative_poisson_reconstruction,
                         repsr.fused_iterative_reconstruction):
            updates, threshold, max_iter = [], 0.175, 8
            for fraction in (0.001, 0.1, 1.0):
                with self.subTest(function=function.__name__,
                                  fraction=fraction):
                    _, normals = function(
                        cloud(self.noisy[:3000]), max_iter=max_iter, depth=5,
                        threshold=threshold, stop_fraction=fraction)
                    updates.append(len(normals) - 1)
                    changes = np.sort(np.linalg.norm(
                        np.diff(normals, axis=0), axis=2), 1)
                    means = changes[
                        :, -int(np.ceil(3000 * fraction)):].mean(1)
                    self.assertTrue((means[:-1] >= threshold).all())
                    if updates[-1] < max_iter:
                        self.assertLess(means[-1], threshold)
            self.assertEqual(updates, sorted(updates, reverse=True))
            self.assertLess(updates[-1], updates[0])
            for fraction in (0.0, 1.5):
                with self.assertRaises(ValueError):
                    function(cloud(self.points), stop_fraction=fraction)


class SurfaceTest(unittest.TestCase):
    """The surfaces have no cracks between octree leaves of several depths."""

    def check_closed(
        self, vertices: np.ndarray, triangles: np.ndarray,
    ) -> None:
        """Check that every edge is in two faces, once in each direction."""
        self.assertGreater(len(triangles), 0)
        triangles = np.asarray(triangles, dtype=np.int64)
        ends = np.concatenate([triangles[:, [i, i - 1]] for i in range(3)])
        edges = np.sort(ends @ [len(vertices), 1])
        self.assertTrue(np.all(np.diff(edges) > 0))
        np.testing.assert_array_equal(
            edges, np.sort(ends @ [1, len(vertices)]))

    def test_random_octrees(self) -> None:
        """Neighbours of any depths, and any signs at the corners."""
        finest = 4
        for seed in range(10):
            with self.subTest(seed=seed):
                rng = np.random.default_rng(seed)
                value = rng.normal(size=(17, 17, 17))
                for side in (0, -1):   # outside on the border of the domain
                    value[side] = value[:, side] = value[:, :, side] = -1
                leaves, values, cells = {}, {}, np.arange(8)
                for d in range(1, finest + 1):
                    split = rng.random(len(cells)) < (0.5 if d < finest else 0)
                    leaves[d] = np.sort(cells[~split])
                    corners = _decode(leaves[d], 1 << d)[:, None] + _CORNERS
                    values[d] = value[tuple(
                        np.moveaxis(corners << (finest - d), -1, 0))]
                    children = _decode(cells[split], 1 << d)[:, None] * 2 \
                        + _CORNERS
                    cells = _encode(children, 2 << d).ravel()
                self.check_closed(*_surface(leaves, values))

    def test_uneven_sampling(self) -> None:
        """The surfaces of the three functions, with several depths."""
        points, truth = uneven_torus(1500)
        vertices, triangles, _ = repsr.poisson_reconstruction(points, truth)
        self.check_closed(vertices, triangles)
        self.assertAlmostEqual(
            signed_volume(vertices, triangles) / VOLUME, 1.0, delta=0.01)
        for function in (repsr.iterative_poisson_reconstruction,
                         repsr.fused_iterative_reconstruction):
            with self.subTest(function=function.__name__):
                for mesh in function(cloud(points), max_iter=2)[0]:
                    self.check_closed(mesh.vertices, mesh.triangles)


class NormalUpdateTest(unittest.TestCase):
    """The update of the normals."""

    def test_votes(self) -> None:
        """Against a loop over the faces, as iPSR is written."""
        points, start = torus(60)
        rng = np.random.default_rng(0)
        vertices = rng.normal(size=(90, 3))
        triangles = np.arange(90).reshape(30, 3)
        # at most half of the points vote (k = 50 of 60)
        for k, weighted in ((1, False), (3, False), (3, True), (50, False)):
            with self.subTest(k=k, weighted=weighted):
                expected = np.zeros_like(points)
                for a, b, c in vertices[triangles]:
                    distance = np.linalg.norm(points - (a + b + c) / 3, axis=1)
                    for i in np.argsort(distance)[:min(k, 30)]:
                        expected[i] += np.cross(b - a, c - a) / (
                            distance[i] if weighted else 1)
                voted = np.any(expected != 0, axis=1)
                expected[~voted] = start[~voted]
                expected /= np.linalg.norm(expected, axis=1, keepdims=True)
                np.testing.assert_allclose(_update_normals(
                    start, (vertices, triangles), KDTree(points), k,
                    weighted=weighted), expected, atol=1e-4)
                # the black box, with this surface at every iteration
                with mock.patch("repsr.ipsr.poisson_reconstruction",
                                return_value=(vertices, triangles, None)), \
                        mock.patch("repsr.ipsr.initial_normal",
                                   return_value=start):
                    normals = repsr.iterative_poisson_reconstruction(
                        cloud(points), max_iter=2, k_neighbors=k,
                        weighted=weighted)[1]
                np.testing.assert_allclose(normals[1], expected, atol=1e-4)

    def test_a_mesh_without_faces_keeps_the_normals(self) -> None:
        """There is no vote: the points keep the normals they have."""
        points, truth = torus(50)
        empty = np.empty((0, 3)), np.empty((0, 3), dtype=np.int64)
        new = _update_normals(
            truth, empty, KDTree(points), 10, weighted=False)
        np.testing.assert_allclose(new, truth)
        # the black box: a solver which finds no surface
        with mock.patch("repsr.ipsr.poisson_reconstruction",
                        return_value=(*empty, None)):
            meshes, normals = repsr.iterative_poisson_reconstruction(
                cloud(points))
        self.assertEqual(len(meshes[-1].triangles), 0)
        np.testing.assert_allclose(normals[-1], normals[0])

    def test_fused_keeps_the_normals_inside_a_closed_piece(self) -> None:
        """Its votes cancel out: what is left is rounding.

        A small closed sphere around the first sample (k = 1: the only one it
        votes for), an open triangle at the second one and nothing at the third
        one.
        """
        samples = np.array([[0.1, 0.2, 0.3], [2.0, 0, 0], [9.0, 0, 0]])
        sphere = o3d.geometry.TriangleMesh.create_sphere(0.01)
        vertices = np.asarray(sphere.vertices) + samples[0]
        triangle = np.array([[2.0, 0, 0], [2.1, 0, 0], [2.0, 0.1, 0]])
        triangles = np.concatenate([
            np.asarray(sphere.triangles), [np.arange(3) + len(vertices)]])
        vertices = np.concatenate([vertices, triangle])
        normals = np.eye(3)[[0, 1, 0]]
        new = _update_normals(
            normals, (vertices, triangles), KDTree(samples), 1, weighted=False)
        np.testing.assert_allclose(new, [[1, 0, 0], [0, 0, 1], [1, 0, 0]])

    def test_black_box_does_not_depend_on_the_unit(self) -> None:
        """The same normals in another unit: a power of two, no rounding."""
        points = torus(1000)[0]
        for weighted in (False, True):
            with self.subTest(weighted=weighted):
                (_, normals), (_, small) = (
                    repsr.iterative_poisson_reconstruction(
                        cloud(points * unit), max_iter=2, depth=6, seed=0,
                        init_method="random", weighted=weighted)
                    for unit in (1.0, 2.0 ** -20))
                self.assertGreater(np.abs(normals[1] - normals[0]).max(), 0.1)
                np.testing.assert_allclose(small[1], normals[1], atol=1e-6)


class RightHandSideTest(unittest.TestCase):
    """The right-hand side of the linear systems."""

    def test_of_a_constant(self) -> None:
        """Summed over the nodes, ``<grad phi, V>`` is ``<grad 1, V> = 0``.

        Also with cells on the border of the domain.
        """
        rng = np.random.default_rng(0)
        for depth in (1, 2, 4):
            for refine in (False, True):
                with self.subTest(depth=depth, refine=refine):
                    res = 1 << depth
                    cells = res // 2 if refine else res
                    keys = _encode(
                        _decode(np.arange(cells ** 3), cells), res + 1)
                    field = rng.normal(size=(len(keys), 3))
                    values = _divergence(keys, field, res, refine=refine)[1]
                    self.assertGreater(np.abs(values).max(), 1e-3)
                    self.assertAlmostEqual(values.sum(), 0.0, places=10)

    def test_on_the_active_nodes(self) -> None:
        """The same as with complete depths.

        Every depth has the splats of the coarser ones in a large enough
        region.
        """
        points, truth = torus(3000)
        active, complete = (systems(
            points, depth=6, full_depth=full_depth, point_weight=10.0,
            boundary="neumann") for full_depth in (2, 6))
        normals = truth[np.unique(active.group, return_index=True)[1]]
        for one, values, other, expected in zip(
                active.levels, active.right_hand_side(normals),
                complete.levels, complete.right_hand_side(normals),
                strict=True):
            with self.subTest(depth=one.dep.depth):
                nodes = np.searchsorted(other.dep.keys, one.dep.keys)
                np.testing.assert_allclose(values, expected[nodes], atol=1e-12)


class InitialNormalTest(unittest.TestCase):
    """The initial normals."""

    @classmethod
    def setUpClass(cls) -> None:
        """Sample the torus."""
        cls.points, cls.truth = torus(4000)

    def test_unit_length(self) -> None:
        """The normals of every method have the length 1."""
        for method in ("random", "estimate", "heuristic", "visibility"):
            with self.subTest(method=method):
                normals = repsr.initial_normal(
                    cloud(self.points), method, seed=0)
                self.assertEqual(normals.shape, self.points.shape)
                np.testing.assert_allclose(
                    np.linalg.norm(normals, axis=1), 1.0)

    def test_visibility_of_many_points(self) -> None:
        """From a part of them: the same normals, except for a few."""
        points, truth = torus(8000)
        normals = repsr.initial_normal(
            cloud(points), "visibility", most=4000)
        self.assertEqual(normals.shape, points.shape)
        self.assertLessEqual(len(np.unique(normals, axis=0)), 4000)
        self.assertGreater(outward(normals, truth), 0.95)
        # at least 20,000 in the fused solver, or a tenth of the samples
        for n, most in ((8000, 20000), (210000, 21000)):
            problem = mock.Mock(samples=np.zeros((n, 3)))
            with self.subTest(n=n), \
                    mock.patch("repsr.fused._Problem", return_value=problem), \
                    mock.patch("repsr.fused.initial_normal",
                               side_effect=InterruptedError) as initial, \
                    self.assertRaises(InterruptedError):
                repsr.fused_iterative_reconstruction(cloud(points))
            self.assertEqual(initial.call_args.kwargs["most"], most)

    def test_seed(self) -> None:
        """A seed gives the same normals again, another seed other ones."""
        for method in ("random", "heuristic"):
            with self.subTest(method=method):
                first, second, other = (repsr.initial_normal(
                    cloud(self.points), method, seed=s) for s in (5, 5, 6))
                np.testing.assert_array_equal(first, second)
                self.assertFalse(np.allclose(first, other))

    def test_random_is_uniform_on_the_sphere(self) -> None:
        """Uniform on the sphere: every coordinate is uniform in [-1, 1]."""
        normals = repsr.initial_normal(
            cloud(np.zeros((200000, 3))), "random", seed=0)
        self.assertLess(np.abs(normals.mean(0)).max(), 0.01)
        np.testing.assert_allclose((normals ** 2).mean(0), 1 / 3, atol=0.01)
        np.testing.assert_allclose(np.abs(normals).mean(0), 0.5, atol=0.01)

    def test_estimate_ignores_the_normals_of_the_input(self) -> None:
        """Else, they would give away the side of the surface."""
        with_normals = repsr.initial_normal(
            cloud(self.points, self.truth), "estimate")
        without = repsr.initial_normal(cloud(self.points), "estimate")
        np.testing.assert_allclose(with_normals, without)

    def test_visibility_is_outward(self) -> None:
        """The points are seen from outside."""
        normals = repsr.initial_normal(cloud(self.points), "visibility")
        self.assertGreater(outward(normals, self.truth), 0.99)

    def test_visibility_of_hidden_points(self) -> None:
        """They take the normal of the nearest point which is seen.

        About half of the points of a noisy sphere are hidden behind others.
        One direction for all of them points inward on one side.
        """
        rng = np.random.default_rng(0)
        truth = rng.normal(size=(8000, 3))
        truth /= np.linalg.norm(truth, axis=1, keepdims=True)
        points = truth * (1 + 0.05 * rng.normal(size=(8000, 1)))
        normals = repsr.initial_normal(cloud(points), "visibility")
        np.testing.assert_allclose(np.linalg.norm(normals, axis=1), 1.0)
        for side in (truth[:, 0] < 0, truth[:, 0] > 0):
            self.assertGreater(outward(normals[side], truth[side]), 0.99)

    def test_estimate_far_from_the_origin(self) -> None:
        """The same normals as near the origin."""
        near, far = (repsr.initial_normal(
            cloud(self.points + shift), "estimate") for shift in (0, 1e6))
        self.assertGreater(np.abs((near * far).sum(1)).min(), 0.99)

    def test_unknown_method(self) -> None:
        """Another method is an error."""
        with self.assertRaises(ValueError):
            repsr.initial_normal(cloud(self.points), "unknown")


class InwardNormalsTest(unittest.TestCase):
    """The side of the normals which are given to ``psr``."""

    def test_closed_surface(self) -> None:
        """Whatever the place and the length of the normals.

        Some of them are wrong or not finite.
        """
        points, truth = torus(3000)
        rng = np.random.default_rng(0)
        wrong = 0.2
        mixed = np.where(rng.random((3000, 1)) < wrong, -truth, truth)
        mixed *= rng.uniform(0.1, 10, (3000, 1))
        mixed[::50] = np.nan
        for normals in (truth, mixed):
            for shift in (0.0, 1e4):
                with self.subTest(shift=shift):
                    self.assertFalse(
                        normals_point_inward(points + shift, normals))
                    self.assertTrue(
                        normals_point_inward(points + shift, -normals))

    def test_open_surface(self) -> None:
        """Which side is inside is not known: they are never turned around."""
        x, y = np.random.default_rng(0).uniform(-1, 1, (2, 3000))
        points = np.stack([x, y, 0.2 * np.sin(5 * x)], 1)
        normals = np.stack([-np.cos(5 * x), 0 * x, np.ones_like(x)], 1)
        self.assertFalse(normals_point_inward(points, normals))
        self.assertFalse(normals_point_inward(points, -normals))
        self.assertFalse(normals_point_inward(points, 0 * normals))


if __name__ == "__main__":
    unittest.main()
