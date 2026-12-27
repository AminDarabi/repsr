# Copyright (c) 2024-2026 Amin Darabi
# SPDX-License-Identifier: BSD-2-Clause
#
# This project started as a course project (IFT6113, Université de Montréal,
# Fall 2024) and has been developed further since then.
"""Regression tests on an analytic torus, whose surface and normals are known.

Run with ``pytest``, after ``pip install -e ".[test]"``.
"""

# the tests of pytest are plain assert statements
# ruff: noqa: S101

import tracemalloc
from collections.abc import Callable
from unittest import mock

import numpy as np
import open3d as o3d
import pytest
from scipy.spatial import KDTree

import repsr
from repsr.fused import _Problem, _update_normals
from repsr.psr import (
    _CORNERS,
    _decode,
    _Depth,
    _divergence,
    _encode,
    _fewer_triangles,
    _fill,
    _solve_depth,
    _surface,
)
from repsr.utility import (
    Boundary,
    InitMethod,
    estimate_noise,
    find_outliers,
    normals_point_inward,
    signed_volume,
)

MAJOR, MINOR = 1.0, 0.4
DIAGONAL = float(np.linalg.norm([2 * (MAJOR + MINOR)] * 2 + [2 * MINOR]))
VOLUME = 2 * np.pi ** 2 * MAJOR * MINOR ** 2

NOISE = 0.05   # of the noisy points
NEARLY_ALL = 0.99   # of the normals are on the correct side
FEW = 25   # meshes: the loops stop before their limits, 30 and 60 updates

# the meshes and the normals of the iterations
Result = tuple[list[o3d.geometry.TriangleMesh], list[np.ndarray]]
Reconstruction = Callable[..., Result]

both_functions = pytest.mark.parametrize("function", [
    repsr.iterative_poisson_reconstruction,
    repsr.fused_iterative_reconstruction,
])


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


def volume(vertices: np.ndarray, triangles: np.ndarray) -> float:
    """Volume inside a surface, over the one of the torus."""
    return signed_volume(vertices, triangles) / VOLUME


def outward(normals: np.ndarray, truth: np.ndarray) -> float:
    """Share of the normals on the side of the true ones."""
    return float((np.einsum("ij,ij->i", normals, truth) > 0).mean())


def systems(points: np.ndarray, **options: object) -> _Problem:
    """Build the systems of the fused solver, as ``psr`` by default."""
    return _Problem(points, **{
        "full_depth": 5, "samples_per_node": 1.5, "scale": 1.1, "k_area": 16,
        **options})


def check(
    result: Result, truth: np.ndarray, *, side: float = NEARLY_ALL,
    error: float = 1e-3, most: float = np.inf,
) -> None:
    """Check that the result is correctly oriented and accurate.

    More than ``side`` of the normals are on the side of the true ones, the
    error of the surface is below ``error``, and there are less than ``most``
    meshes.
    """
    meshes, normals = result
    assert len(meshes) == len(normals)
    assert len(meshes) < most
    assert outward(normals[-1], truth) > side
    mesh = meshes[-1]
    assert signed_volume(mesh.vertices, mesh.triangles) > 0
    assert surface_error(mesh) < error


def check_closed(vertices: np.ndarray, triangles: np.ndarray) -> None:
    """Check that every edge is in two faces, once in each direction."""
    assert len(triangles) > 0
    triangles = np.asarray(triangles, dtype=np.int64)
    ends = np.concatenate([triangles[:, [i, i - 1]] for i in range(3)])
    edges = np.sort(ends @ [len(vertices), 1])
    assert np.all(np.diff(edges) > 0)
    np.testing.assert_array_equal(edges, np.sort(ends @ [1, len(vertices)]))


@pytest.fixture
def points() -> np.ndarray:
    """Sample the torus."""
    return torus(4000)[0]


@pytest.fixture
def truth() -> np.ndarray:
    """Outward normals of these points."""
    return torus(4000)[1]


class TestTorus:
    """The reconstructions of a torus of 4000 points."""

    def test_poisson_with_exact_normals(
        self, points: np.ndarray, truth: np.ndarray,
    ) -> None:
        """The surface and the volume of the torus."""
        vertices, triangles, _ = repsr.poisson_reconstruction(
            points, truth, depth=7, point_weight=10.0)
        mesh = o3d.geometry.TriangleMesh(
            o3d.utility.Vector3dVector(vertices),
            o3d.utility.Vector3iVector(triangles))
        assert surface_error(mesh) == pytest.approx(0, abs=5e-4)
        assert volume(vertices, triangles) == pytest.approx(1, abs=0.01)

    @pytest.mark.parametrize("n", [1000, 4000])
    @pytest.mark.parametrize("boundary", ["neumann", "dirichlet"])
    def test_poisson_without_screening(
        self, n: int, boundary: Boundary,
    ) -> None:
        """The border of the domain matters most there.

        The only thing which fixes the surface is that the right-hand side sums
        to zero.
        """
        vertices, triangles, _ = repsr.poisson_reconstruction(
            *torus(n), point_weight=0.0, boundary=boundary)
        assert volume(vertices, triangles) == pytest.approx(1, abs=0.03)

    def test_fewer_cells(self, points: np.ndarray, truth: np.ndarray) -> None:
        """About the same surface, from fewer nodes at the finest depth."""
        nodes = {}

        def count(dep: _Depth, *args: object, **options: object) -> _Depth:
            nodes.setdefault(fewer, []).append(len(dep.keys))
            return _solve_depth(dep, *args, **options)

        for fewer in (False, True):
            with mock.patch("repsr.psr._solve_depth", side_effect=count):
                vertices, triangles, _ = repsr.poisson_reconstruction(
                    points, truth, fewer_cells=fewer)
            assert volume(vertices, triangles) == pytest.approx(1, abs=0.01)
        # only at the finest depth
        assert nodes[True][:-1] == nodes[False][:-1]
        assert nodes[True][-1] < 0.8 * nodes[False][-1]
        problem = systems(points, depth=8, point_weight=2.0,
                          boundary="neumann", fewer_cells=True)
        assert [len(level.dep.keys) for level in problem.levels] == nodes[True]

    @pytest.mark.parametrize("boundary", ["neumann", "dirichlet"])
    def test_one_matrix_in_memory(
        self, boundary: Boundary, points: np.ndarray, truth: np.ndarray,
    ) -> None:
        """The matrix of a depth is written once, and never copied."""
        depths = []

        def measure(dep: _Depth, *args: object, **options: object) -> _Depth:
            tracemalloc.start()
            solution = _solve_depth(dep, *args, **options)
            depths.append((len(dep.keys), tracemalloc.get_traced_memory()[1]))
            tracemalloc.stop()
            return solution

        with mock.patch("repsr.psr._solve_depth", side_effect=measure):
            repsr.poisson_reconstruction(points, truth, boundary=boundary)
        nodes, peak = max(depths)   # the largest depth
        # 27 entries per node: a value of 8 bytes, and a column of 4
        matrix = 27 * (8 + 4) * nodes
        assert peak < 2 * matrix

    @pytest.mark.parametrize(("function", "solver", "more"), [
        (repsr.iterative_poisson_reconstruction,
         "repsr.ipsr.poisson_reconstruction", {}),
        (repsr.fused_iterative_reconstruction, "repsr.fused._Problem",
         {"full_depth": 4, "samples_per_node": 2.0, "k_area": 12}),
    ])
    def test_options_reach_the_solvers(
        self, function: Reconstruction, solver: str, more: dict[str, float],
        points: np.ndarray,
    ) -> None:
        """The two functions with a loop pass them on."""
        options = {"depth": 7, "point_weight": 4.0, "scale": 1.3,
                   "boundary": "neumann", "fewer_cells": True, **more}
        with (
            mock.patch(solver, side_effect=InterruptedError) as called,
            pytest.raises(InterruptedError),
        ):
            function(cloud(points), **options)
        assert options.items() <= called.call_args.kwargs.items()

    @both_functions
    @pytest.mark.parametrize(("options", "updates"), [
        ({"max_iter": 2, "threshold": 0.0}, 2), ({"threshold": 3.0}, 1)])
    def test_end_of_the_loop(
        self, function: Reconstruction, options: dict[str, float],
        updates: int, points: np.ndarray,
    ) -> None:
        """After ``max_iter`` updates, or at the first one below ``threshold``.

        A normal changes by 2 at most.
        """
        meshes, _ = function(cloud(points), depth=5, **options)
        assert len(meshes) == updates + 1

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
        assert not thin[vertices[:, 2] > above].any()
        assert thin[vertices[:, 2] < below].mean() > NEARLY_ALL
        cell = 1.5 * 2 * np.pi / len(points)   # the area of 1.5 samples
        size = 1.1 * np.ptp(points, axis=0).max()
        assert np.median(densities) == pytest.approx(
            np.log2(size / np.sqrt(cell)), abs=0.1)
        assert repsr.poisson_reconstruction(
            points, points, depth=4, densities=False)[2] is None

    def test_fused(self, points: np.ndarray, truth: np.ndarray) -> None:
        """The default options: an accurate surface in a few iterations."""
        result = repsr.fused_iterative_reconstruction(cloud(points))
        check(result, truth, most=FEW)

    @pytest.mark.parametrize("seed", [0, 1])
    def test_fused_from_random_normals(
        self, seed: int, points: np.ndarray, truth: np.ndarray,
    ) -> None:
        """The boundary fixes the outside: no need of good first normals."""
        result = repsr.fused_iterative_reconstruction(
            cloud(points), init_method="random", seed=seed)
        check(result, truth, most=FEW)

    @pytest.mark.parametrize(
        "options", [{}, {"init_method": "random", "seed": 3}])
    def test_fused_is_reproducible(
        self, options: dict[str, object], points: np.ndarray,
    ) -> None:
        """The default initial normals do not depend on a seed."""
        first, second = (repsr.fused_iterative_reconstruction(
            cloud(points), **options)[1] for _ in range(2))
        assert len(first) == len(second)
        np.testing.assert_allclose(first[-1], second[-1])

    @both_functions
    def test_final_point_weight(
        self, function: Reconstruction, points: np.ndarray,
    ) -> None:
        """Another screening for the last mesh only.

        The same iterations and normals, another final surface.
        """
        results = [function(
            cloud(points), max_iter=3, depth=7, seed=0,
            final_point_weight=weight) for weight in (None, 10.0, 0.5)]
        default, same, other = (
            [np.asarray(mesh.vertices) for mesh in meshes]
            for meshes, _ in results)
        for normals in results[1:]:
            np.testing.assert_allclose(normals[1][-1], results[0][1][-1])
        # the weight of the iterations: nothing changes
        assert len(same) == len(default)
        for mesh, twin in zip(default, same, strict=True):
            np.testing.assert_allclose(twin, mesh)
        # another weight: only the last mesh changes
        assert len(other) == len(default)
        for mesh, twin in zip(default[:-1], other[:-1], strict=True):
            np.testing.assert_allclose(twin, mesh)
        assert len(other[-1]) > 0
        assert other[-1].shape != default[-1].shape or not np.allclose(
            other[-1], default[-1])

    @pytest.mark.parametrize("seed", [0, 1, 2])
    def test_black_box(
        self, seed: int, points: np.ndarray, truth: np.ndarray,
    ) -> None:
        """The outside is outside, also from random normals.

        The function is zero on the border.
        """
        result = repsr.iterative_poisson_reconstruction(
            cloud(points), init_method="random", seed=seed)
        # the first normals are the initial ones
        np.testing.assert_allclose(
            result[1][0], repsr.initial_normal(cloud(points), "random", seed))
        # stopped by the threshold, not by the 30 iterations
        check(result, truth, most=20)

    def test_black_box_visibility(
        self, points: np.ndarray, truth: np.ndarray,
    ) -> None:
        """The default initial normals: converges in a few iterations."""
        result = repsr.iterative_poisson_reconstruction(cloud(points))
        check(result, truth, most=8)

    @both_functions
    def test_input_is_not_modified(
        self, function: Reconstruction, points: np.ndarray, truth: np.ndarray,
    ) -> None:
        """The points and the normals of the input stay the same."""
        given = cloud(points, truth)
        function(given, max_iter=1, init_method="estimate", seed=0)
        np.testing.assert_array_equal(np.asarray(given.points), points)
        np.testing.assert_array_equal(np.asarray(given.normals), truth)

    @both_functions
    def test_a_few_points(
        self, function: Reconstruction, points: np.ndarray,
    ) -> None:
        """Fewer points than neighbors, or without a convex hull.

        On a line or a plane there is none.
        """
        square = np.c_[points[:30, :2], np.zeros(30)]
        for few in (points[:8], points[:4], _CORNERS.astype(float), square,
                    square * [1, 0, 0]):
            meshes, normals = function(
                cloud(few), max_iter=2, depth=4, seed=0)
            assert len(meshes) == len(normals)
            assert normals[-1].shape == few.shape
            assert np.isfinite(normals[-1]).all()

    def test_a_few_points_vote_on_their_side(self) -> None:
        """A normal update needs votes of one side: k = 10 of 8 points."""
        corners = _CORNERS.astype(float)
        normals = repsr.fused_iterative_reconstruction(cloud(corners))[1]
        assert outward(normals[-1], corners - 0.5) > NEARLY_ALL

    @pytest.mark.parametrize("options", [{}, {"full_depth": 0}, {"depth": 0}])
    def test_a_single_depth(self, options: dict[str, int]) -> None:
        """It is complete whatever ``full_depth``.

        At depth 0 there would be no surface.
        """
        corner = np.eye(4)[:, :3]
        assert len(repsr.poisson_reconstruction(
            corner, corner - 0.25, **options)[1]) > 0
        assert repsr.fused_iterative_reconstruction(
            cloud(corner), max_iter=1, **options)[0][-1].has_triangles()

    @pytest.mark.parametrize("boundary", ["neumann", "dirichlet"])
    def test_fused_solver_equals_psr(self, boundary: Boundary) -> None:
        """The same surface, from systems which are built once.

        Uneven sampling: several depths. Every point has its own cell at the
        maximum depth (``psr`` adds the normals of the points of a cell). With
        all the triangles, as in the loop.
        """
        points, normals = uneven_torus(4000)
        vertices, triangles, _ = repsr.poisson_reconstruction(
            points, normals, depth=14, point_weight=10.0,
            cg_tol=1e-10, cg_iters=1000, boundary=boundary,
            fewer_triangles=False)
        problem = systems(
            points, depth=14, point_weight=10.0, boundary=boundary)
        assert len(problem.count) == len(points)
        samples = np.zeros_like(normals)
        samples[problem.group] = normals
        others, faces = problem.reconstruct(samples, 1e-10, 1000)
        np.testing.assert_array_equal(faces, triangles)
        np.testing.assert_allclose(
            np.asarray(problem.mesh(others, faces).vertices),
            vertices, atol=1e-6)

    @pytest.mark.parametrize("seed", [0, 1, 2])
    def test_black_box_neumann(
        self, seed: int, points: np.ndarray, truth: np.ndarray,
    ) -> None:
        """The solver leaves the sign of the normals free: fixed at the end."""
        result = repsr.iterative_poisson_reconstruction(
            cloud(points), init_method="random", seed=seed,
            boundary="neumann")
        check(result, truth, most=31)

    @pytest.mark.parametrize("seed", [0, 1, 4, 6])
    def test_fused_neumann(
        self, seed: int, points: np.ndarray, truth: np.ndarray,
    ) -> None:
        """The sign of the normals is free there, and fixed at the end.

        Some of these runs end inside out.
        """
        result = repsr.fused_iterative_reconstruction(
            cloud(points), init_method="random", seed=seed,
            boundary="neumann")
        check(result, truth)

    @both_functions
    def test_unknown_boundary(
        self, function: Reconstruction, points: np.ndarray,
    ) -> None:
        """Another boundary is an error: the option reaches the solvers."""
        with pytest.raises(ValueError, match="Unknown boundary"):
            function(cloud(points), boundary="Neumann")

    @both_functions
    @pytest.mark.parametrize("turned", [False, True])
    def test_open_surface(
        self, function: Reconstruction, *, turned: bool,
    ) -> None:
        """A terrain, which cuts the domain: open, and on one side.

        Turned and noisy, its visibility normals are a mix of both sides.
        """
        rng = np.random.default_rng(0)
        x, y = rng.uniform(-1, 1, (2, 1500))
        points = np.stack([x, y, 0.2 * (np.sin(5 * x) + np.cos(4 * y))], 1)
        truth = np.stack([-np.cos(5 * x), 0.8 * np.sin(4 * y),
                          np.ones_like(x)], 1)
        if turned:
            turn = np.linalg.qr(rng.normal(size=(3, 3)))[0]
            points = points @ turn + 0.02 * rng.normal(size=points.shape)
            truth = truth @ turn
        meshes, normals = function(
            cloud(points), init_method="estimate", boundary="neumann")
        side = outward(normals[-1], truth)
        assert max(side, 1 - side) == pytest.approx(1, abs=0.02)
        assert len(meshes) < FEW
        assert not meshes[-1].is_edge_manifold(allow_boundary_edges=False)


class TestNoise:
    """Noisy points and outliers, in the fused solver."""

    @pytest.fixture
    def points(self) -> np.ndarray:
        """More points than in the other tests."""
        return torus(10000)[0]

    @pytest.fixture
    def truth(self) -> np.ndarray:
        """Outward normals of these points."""
        return torus(10000)[1]

    @pytest.fixture
    def noisy(self, points: np.ndarray) -> np.ndarray:
        """Add noise to these points."""
        rng = np.random.default_rng(0)
        return points + NOISE * rng.normal(size=points.shape)

    @pytest.fixture
    def stray(self) -> np.ndarray:
        """Points anywhere around the torus."""
        return np.random.default_rng(1).uniform(-1.5, 1.5, (1000, 3))

    @pytest.mark.parametrize("noise", [0.04, 0.06, 0.1])
    def test_estimate_noise(self, noise: float, points: np.ndarray) -> None:
        """The noise which was added."""
        moved = np.random.default_rng(1).normal(size=points.shape)
        assert estimate_noise(points + noise * moved) == pytest.approx(
            noise, rel=0.12)

    def test_estimate_noise_of_integers(self, noisy: np.ndarray) -> None:
        """The squares of these coordinates overflow."""
        whole = (1e6 * noisy).astype(np.int32)
        assert estimate_noise(whole) == pytest.approx(1e6 * NOISE, rel=0.12)

    def test_estimate_no_noise(self, points: np.ndarray) -> None:
        """A surface, a few points of it, and the lines of a scan."""
        angle, z = np.meshgrid(np.arange(0, 6.28, 0.05), np.arange(-1, 1, 0.2))
        lines = np.stack([np.cos(angle), np.sin(angle), z], 2).reshape(-1, 3)
        for clean in (points, points[:500], points[:10], lines):
            assert estimate_noise(clean) == 0

    def test_estimate_noise_of_thin_walls(
        self, noisy: np.ndarray, truth: np.ndarray,
    ) -> None:
        """At most a quarter of the distance of the two sides.

        For a flat wall which is thinner than twice the distance between its
        points, and for a hollow torus.
        """
        wall = np.random.default_rng(0).uniform(-1, 1, (4000, 3))
        wall[:, 2] = np.where(wall[:, 2] > 0, 0.02, -0.02)
        both = hollow(*torus(3000), 0.1, np.random.default_rng(0))
        for sides, distance in ((wall, 0.04), (both, 0.1)):
            assert estimate_noise(sides) < 0.26 * distance
        # a little thicker: no noise, because one side alone shows none
        wall[:, 2] *= 1.5
        assert estimate_noise(wall) == 0
        # with noise, the two sides only show in larger neighborhoods
        both = hollow(noisy, truth, 0.2, np.random.default_rng(0))
        assert estimate_noise(both) / NOISE == pytest.approx(0.8, abs=0.3)
        # with more noise they look like one layer: only the visible side
        # counts
        rng = np.random.default_rng(0)
        both = hollow(*torus(20000), 0.25, rng)
        both += 0.08 * rng.normal(size=(20000, 3))
        assert estimate_noise(both) == pytest.approx(0.08, rel=0.3)

    def test_estimate_noise_of_thinned_points(self) -> None:
        """One point per voxel: they fill a layer of noise evenly.

        This looks more like the two sides of a wall.
        """
        def thinned(points: np.ndarray, size: float) -> np.ndarray:
            return np.asarray(cloud(points).voxel_down_sample(size).points)

        rng = np.random.default_rng(0)
        points = torus(50000)[0]
        noisy = points + 0.05 * rng.normal(size=points.shape)
        assert estimate_noise(
            thinned(noisy, 0.05)) / 0.05 == pytest.approx(1.2, abs=0.3)
        wall = rng.uniform(-1, 1, (60000, 3))
        wall[:, 2] = np.where(wall[:, 2] > 0, 0.025, -0.025)
        assert estimate_noise(thinned(wall, 0.04)) < 0.26 * 0.05
        # the corners of the voxels, which are not parallel to the wall
        sin, cos = np.sin(0.4), np.cos(0.4)
        wall = wall @ [[cos, 0, sin], [0, 1, 0], [-sin, 0, cos]]
        corners = 0.04 * np.unique(np.floor(wall / 0.04), axis=0)
        assert estimate_noise(corners) < 0.26 * 0.05

    @pytest.mark.parametrize("closed", [False, True])
    def test_estimate_noise_of_open_surfaces(self, *, closed: bool) -> None:
        """They are seen from both sides."""
        rng = np.random.default_rng(0)
        points = np.c_[rng.uniform(-1, 1, (10000, 2)), np.zeros(10000)]
        points = points + 0.03 * rng.normal(size=points.shape)
        assert estimate_noise(points, closed=closed) == pytest.approx(
            0.03, rel=0.12)

    @pytest.mark.parametrize(
        ("boundary", "closed"), [("neumann", False), ("dirichlet", True)])
    def test_estimate_noise_gets_the_boundary(
        self, boundary: Boundary, *, closed: bool, points: np.ndarray,
    ) -> None:
        """The surface is open with "neumann"."""
        with mock.patch("repsr.fused.estimate_noise",
                        return_value=0.0) as estimate:
            repsr.fused_iterative_reconstruction(
                cloud(points[:1000]), depth=4, max_iter=1, boundary=boundary)
        assert [call.kwargs for call in estimate.call_args_list] == [
            {"closed": closed}]

    def test_estimate_noise_of_a_part(self, noisy: np.ndarray) -> None:
        """Not hidden by copies of a point, or by a few sparse points."""
        ground = np.random.default_rng(1).uniform(-10, 10, (4000, 3))
        ground[:, 2] = -1.0
        for others in (np.zeros((500, 3)), np.zeros((12000, 3)), ground):
            assert estimate_noise(np.concatenate(
                [noisy, others])) == pytest.approx(NOISE, rel=0.12)

    def test_find_outliers(
        self, points: np.ndarray, stray: np.ndarray, noisy: np.ndarray,
    ) -> None:
        """Most of the points around the torus, and nearly none on it."""
        nearly_none, most = 0.001, 0.7
        outliers = find_outliers(np.concatenate([points, stray]))
        assert outliers[:len(points)].mean() < nearly_none
        assert outliers[len(points):].mean() > most
        # copies of a point, more than the others: they are not the scale
        copies = np.concatenate([noisy, np.zeros((12000, 3))])
        assert find_outliers(copies).mean() < nearly_none

    @pytest.mark.parametrize(("seed", "ratio", "noise"), [
        (0, 16, 0.0), (0, 16, 0.05), (2, 32, 0.1)])
    def test_sparse_parts_are_not_outliers(
        self, seed: int, ratio: int, noise: float,
    ) -> None:
        """Fewer points on one half (16 or 32 times), clean and with noise."""
        points = torus(20000, seed)[0]
        sparse = points[:, 0] < 0
        keep = ~sparse | (np.arange(20000) % ratio == 0)
        points += noise * np.random.default_rng(seed).normal(size=points.shape)
        few = 0.02
        assert find_outliers(points[keep])[sparse[keep]].mean() < few

    def test_scan_lines_are_not_outliers(self, points: np.ndarray) -> None:
        """Every second line with a five times larger step."""
        lines = [np.stack(np.broadcast_arrays(
            np.arange(-1, 1, step), 0.2 * i, 0.0), 1)
            for i, step in enumerate([0.01, 0.002] * 5)]
        lines = np.concatenate(lines)
        lines += 1e-5 * np.random.default_rng(1).normal(size=lines.shape)
        assert not find_outliers(lines).any()
        # three scan lines around a ball: the 32 nearest points fill a volume,
        # but not the 8 nearest ones
        ball = []
        for height in (-0.15, 0.0, 0.15):
            radius = np.sqrt(0.25 ** 2 - height ** 2)
            angle = np.arange(0, 2 * np.pi, 0.1 / radius)
            ball.append(np.stack(np.broadcast_arrays(
                2 + radius * np.cos(angle), radius * np.sin(angle), height),
                1))
        ball = np.concatenate([points, *ball])
        assert not find_outliers(ball)[len(points):].any()

    def test_single_points_are_outliers(self) -> None:
        """Points in front of a face, an edge and a corner of a cube."""
        rng = np.random.default_rng(0)
        cube = rng.uniform(-1, 1, (10000, 3))
        cube[np.arange(10000), rng.integers(0, 3, 10000)] = rng.choice(
            [-1.0, 1.0], 10000)
        far = np.array([[5.0, 0, 0], [-1.3, 1.3, 0], [6, 6, -6]])
        outliers = find_outliers(np.concatenate([cube, far]))
        assert outliers[-3:].all()
        assert not outliers[:-3].any()
        # not a wire, nor a round bar with few points around which these fill
        # a volume
        along, angle = np.linspace(1, 3, 80), rng.uniform(0, 6.28, 80)
        for size in (0.0, 0.15):
            bar = np.stack([along, size * np.cos(angle),
                            size * np.sin(angle)], 1)
            assert not find_outliers(np.concatenate([cube, bar])).any()

    def test_noise_limits_the_depth(
        self, noisy: np.ndarray, truth: np.ndarray,
    ) -> None:
        """An accurate surface of noisy points, and a worse one without it."""
        result = repsr.fused_iterative_reconstruction(cloud(noisy))
        check(result, truth, side=0.95, error=5e-3, most=FEW)
        # without the limit: a worse surface
        other, _ = repsr.fused_iterative_reconstruction(
            cloud(noisy), noise=0.0, max_iter=10)
        assert surface_error(other[-1]) > 1.5 * surface_error(result[0][-1])

    @pytest.mark.parametrize(("options", "expected"), [
        ({}, [(5, 10.0), (6, 2.0)]),
        ({"point_weight": 1.0}, [(5, 1.0), (6, 1.0)]),
        ({"final_point_weight": 4.0}, [(5, 10.0), (6, 4.0)]),
        ({"boundary": "neumann"}, [(5, 10.0), (6, 2.0)]),
        ({"noise": 0.0}, [(10, 10.0)]),
    ])
    def test_systems_of_noisy_points(
        self, options: dict[str, object], expected: list[tuple[int, float]],
        noisy: np.ndarray,
    ) -> None:
        """The depths and the screening weights of the systems.

        Those of the iterations, then those of the final mesh: one depth finer,
        and a weight of at most 2.
        """
        with mock.patch("repsr.fused._Problem", wraps=_Problem) as problem:
            repsr.fused_iterative_reconstruction(
                cloud(noisy), max_iter=1, **options)
        built = [call.kwargs for call in problem.call_args_list]
        assert [
            (used["depth"], used["point_weight"]) for used in built
        ] == expected
        assert {used["boundary"] for used in built} == {
            options.get("boundary", "dirichlet")}

    def test_outliers_are_left_out(
        self, points: np.ndarray, truth: np.ndarray, stray: np.ndarray,
    ) -> None:
        """They do not change the surface, and get normals too."""
        x = np.concatenate([points, stray])
        meshes, normals = repsr.fused_iterative_reconstruction(cloud(x))
        assert {len(n) for n in normals} == {len(x)}
        assert outward(normals[-1][:len(points)], truth) > NEARLY_ALL
        # they take the normal of the nearest other point
        left_out = find_outliers(x)
        nearest = KDTree(x[~left_out]).query(x[left_out])[1]
        np.testing.assert_array_equal(
            normals[-1][left_out], normals[-1][~left_out][nearest])
        mesh = meshes[-1]
        assert volume(mesh.vertices, mesh.triangles) == pytest.approx(
            1, abs=0.05)
        mesh = repsr.fused_iterative_reconstruction(
            cloud(x), keep_outliers=True, max_iter=5)[0][-1]
        assert volume(mesh.vertices, mesh.triangles) != pytest.approx(
            1, abs=0.05)

    @both_functions
    def test_stop_fraction(
        self, function: Reconstruction, noisy: np.ndarray,
    ) -> None:
        """The part of the changes whose mean stops the loop.

        It stops at the first update where the mean of this part, the largest
        changes, is below the threshold.
        """
        updates, threshold, max_iter = [], 0.175, 8
        for fraction in (0.001, 0.1, 1.0):
            _, normals = function(
                cloud(noisy[:3000]), max_iter=max_iter, depth=5,
                threshold=threshold, stop_fraction=fraction)
            updates.append(len(normals) - 1)
            changes = np.sort(np.linalg.norm(
                np.diff(normals, axis=0), axis=2), 1)
            means = changes[:, -int(np.ceil(3000 * fraction)):].mean(1)
            assert (means[:-1] >= threshold).all()
            if updates[-1] < max_iter:
                assert means[-1] < threshold
        assert updates == sorted(updates, reverse=True)
        assert updates[-1] < updates[0]

    @both_functions
    @pytest.mark.parametrize("fraction", [0.0, 1.5])
    def test_wrong_stop_fraction(
        self, function: Reconstruction, fraction: float, points: np.ndarray,
    ) -> None:
        """A part of the points is more than none, and at most all."""
        with pytest.raises(ValueError, match="stop_fraction"):
            function(cloud(points), stop_fraction=fraction)


class TestSurface:
    """The surfaces have no cracks between octree leaves of several depths."""

    @pytest.mark.parametrize("seed", range(10))
    def test_random_octrees(self, seed: int) -> None:
        """Neighbours of any depths, and any signs at the corners."""
        finest = 4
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
            children = _decode(cells[split], 1 << d)[:, None] * 2 + _CORNERS
            cells = _encode(children, 2 << d).ravel()
        surface = _surface(leaves, values)
        check_closed(*surface)
        check_closed(*_fewer_triangles(*surface))

    @pytest.mark.parametrize("boundary", ["neumann", "dirichlet"])
    def test_fewer_triangles(self, boundary: Boundary) -> None:
        """The same surface with half of the triangles, without new holes."""
        (vertices, triangles, _), (others, fewer, densities) = (
            repsr.poisson_reconstruction(
                *uneven_torus(1500), boundary=boundary, **options)
            for options in ({"fewer_triangles": False}, {}))
        assert len(fewer) / len(triangles) == pytest.approx(0.5, abs=0.02)
        check_closed(others, fewer)
        assert volume(others, fewer) == pytest.approx(
            volume(vertices, triangles), abs=1e-3)
        # no vertex is new, none is left over, and each one has its density
        assert {*map(tuple, others)} < {*map(tuple, vertices)}
        np.testing.assert_array_equal(
            np.unique(fewer), np.arange(len(others)))
        assert len(densities) == len(others)

    def test_fewer_triangles_of_two_polygons(self) -> None:
        """From the vertex nearest to the centre, or around the centre.

        The second polygon has two sides in the face ``x = 0`` of its leaf: a
        diagonal between them could also be one of the leaf behind this face.
        """
        one = np.array([[0, 0, 0.5], [1, 0, 0.7], [1, 1, 0.4], [0, 1, 0.65]])
        two = np.array([[0, 0, 0.5], [0, 0.5, 1], [0.5, 1, 1],
                        [0, 1, 0.5], [0, 0.5, 0], [0.5, 0, 0]])
        u = np.arange(len(one) + len(two))
        v = np.r_[1, 2, 3, 0, 5:10, 4]
        vertices, triangles = _fewer_triangles(*_fill(
            np.concatenate([one, two]), u, v, leaf=np.repeat([0, 1], [4, 6])))
        np.testing.assert_allclose(vertices[len(u):], [two.mean(0)])
        np.testing.assert_array_equal(triangles, [
            [1, 2, 0], [2, 3, 0],
            *([a, b, len(u)] for a, b in zip(u[4:], v[4:], strict=True))])

    def test_fewer_triangles_of_no_surface(self) -> None:
        """There is nothing to fill."""
        empty = np.empty((0, 3)), np.empty((0, 3), dtype=np.int64)
        for before, after in zip(empty, _fewer_triangles(*empty), strict=True):
            np.testing.assert_array_equal(before, after)

    def test_uneven_sampling(self) -> None:
        """The surface of ``psr``, with several depths."""
        vertices, triangles, _ = repsr.poisson_reconstruction(
            *uneven_torus(1500))
        check_closed(vertices, triangles)
        assert volume(vertices, triangles) == pytest.approx(1, abs=0.01)

    @both_functions
    def test_uneven_sampling_in_a_loop(self, function: Reconstruction) -> None:
        """The surfaces of the other functions, with several depths.

        Only the last one has fewer triangles: in the loop they all vote.
        """
        points, _ = uneven_torus(1500)
        meshes, _ = function(cloud(points), max_iter=2)
        for mesh in meshes:
            check_closed(mesh.vertices, mesh.triangles)
        first, second, last = (len(mesh.triangles) for mesh in meshes)
        assert first / second == pytest.approx(1, abs=0.1)
        assert last / second == pytest.approx(0.5, abs=0.05)


class TestNormalUpdate:
    """The update of the normals."""

    @pytest.mark.parametrize(
        ("k", "weighted"), [(1, False), (3, False), (3, True), (50, False)])
    def test_votes(self, k: int, *, weighted: bool) -> None:
        """Against a loop over the faces, as iPSR is written."""
        points, start = torus(60)
        rng = np.random.default_rng(0)
        vertices = rng.normal(size=(90, 3))
        triangles = np.arange(90).reshape(30, 3)
        expected = np.zeros_like(points)
        for a, b, c in vertices[triangles]:
            distance = np.linalg.norm(points - (a + b + c) / 3, axis=1)
            # at most half of the points vote (k = 50 of 60)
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
        with (
            mock.patch("repsr.ipsr.poisson_reconstruction",
                       return_value=(vertices, triangles, None)),
            mock.patch("repsr.ipsr.initial_normal", return_value=start),
        ):
            normals = repsr.iterative_poisson_reconstruction(
                cloud(points), max_iter=2, k_neighbors=k,
                weighted=weighted)[1]
        np.testing.assert_allclose(normals[1], expected, atol=1e-4)

    @pytest.mark.parametrize("weighted", [False, True])
    def test_votes_in_the_fused_loop(self, *, weighted: bool) -> None:
        """The loop updates the normals from its surface, with its options.

        Every point is a sample of its own here.
        """
        points, k = torus(1000)[0], 3
        meshes, normals = repsr.fused_iterative_reconstruction(
            cloud(points), max_iter=1, k_neighbors=k, weighted=weighted)
        surface = (np.asarray(meshes[0].vertices),
                   np.asarray(meshes[0].triangles))
        np.testing.assert_allclose(normals[1], _update_normals(
            normals[0], surface, KDTree(points), k, weighted=weighted),
            atol=1e-4)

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
        assert not meshes[-1].has_triangles()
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

    @pytest.mark.parametrize("weighted", [False, True])
    def test_black_box_does_not_depend_on_the_unit(
        self, *, weighted: bool,
    ) -> None:
        """The same normals in another unit: a power of two, no rounding."""
        points = torus(1000)[0]
        (_, normals), (_, small) = (
            repsr.iterative_poisson_reconstruction(
                cloud(points * unit), max_iter=2, depth=6, seed=0,
                init_method="random", weighted=weighted)
            for unit in (1.0, 2.0 ** -20))
        assert not np.allclose(normals[1], normals[0], atol=0.1)
        np.testing.assert_allclose(small[1], normals[1], atol=1e-6)


class TestRightHandSide:
    """The right-hand side of the linear systems."""

    @pytest.mark.parametrize("depth", [1, 2, 4])
    @pytest.mark.parametrize("refine", [False, True])
    def test_of_a_constant(self, depth: int, *, refine: bool) -> None:
        """Summed over the nodes, ``<grad phi, V>`` is ``<grad 1, V> = 0``.

        Also with cells on the border of the domain. Only at some of the
        nodes, the values are the same.
        """
        res = 1 << depth
        cells = res // 2 if refine else res
        keys = _encode(_decode(np.arange(cells ** 3), cells), res + 1)
        field = np.random.default_rng(0).normal(size=(len(keys), 3))
        nodes, values = _divergence(keys, field, res, refine=refine)
        assert not np.allclose(values, 0, atol=1e-3)
        assert values.sum() == pytest.approx(0, abs=1e-10)
        some = nodes[::3]
        kept, same = _divergence(keys, field, res, refine=refine, nodes=some)
        np.testing.assert_array_equal(kept, some)
        np.testing.assert_allclose(same, values[::3], atol=1e-12)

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
            nodes = np.searchsorted(other.dep.keys, one.dep.keys)
            np.testing.assert_allclose(values, expected[nodes], atol=1e-12)


class TestInitialNormal:
    """The initial normals."""

    @pytest.mark.parametrize(
        "method", ["random", "estimate", "heuristic", "visibility"])
    def test_unit_length(self, method: InitMethod, points: np.ndarray) -> None:
        """The normals of every method have the length 1."""
        normals = repsr.initial_normal(cloud(points), method, seed=0)
        assert normals.shape == points.shape
        np.testing.assert_allclose(np.linalg.norm(normals, axis=1), 1.0)

    def test_visibility_of_many_points(self) -> None:
        """From a part of them: the same normals, except for a few."""
        points, truth = torus(8000)
        most = 4000
        normals = repsr.initial_normal(cloud(points), "visibility", most=most)
        assert normals.shape == points.shape
        assert len(np.unique(normals, axis=0)) <= most
        assert outward(normals, truth) == pytest.approx(1, abs=0.05)

    @pytest.mark.parametrize(
        ("n", "most"), [(8000, 20000), (210000, 21000)])
    def test_visibility_in_the_fused_solver(
        self, n: int, most: int, points: np.ndarray,
    ) -> None:
        """From at least 20,000 samples, or from a tenth of them."""
        problem = mock.Mock(samples=np.zeros((n, 3)))
        with (
            mock.patch("repsr.fused._Problem", return_value=problem),
            mock.patch("repsr.fused.initial_normal",
                       side_effect=InterruptedError) as initial,
            pytest.raises(InterruptedError),
        ):
            repsr.fused_iterative_reconstruction(cloud(points))
        assert initial.call_args.kwargs["most"] == most

    @pytest.mark.parametrize("method", ["random", "heuristic"])
    def test_seed(self, method: InitMethod, points: np.ndarray) -> None:
        """A seed gives the same normals again, another seed other ones."""
        first, second, other = (repsr.initial_normal(
            cloud(points), method, seed=s) for s in (5, 5, 6))
        np.testing.assert_array_equal(first, second)
        assert not np.allclose(first, other)

    def test_random_is_uniform_on_the_sphere(self) -> None:
        """Uniform on the sphere: every coordinate is uniform in [-1, 1]."""
        normals = repsr.initial_normal(
            cloud(np.zeros((200000, 3))), "random", seed=0)
        np.testing.assert_allclose(normals.mean(0), 0, atol=0.01)
        np.testing.assert_allclose((normals ** 2).mean(0), 1 / 3, atol=0.01)
        np.testing.assert_allclose(np.abs(normals).mean(0), 0.5, atol=0.01)

    def test_estimate_ignores_the_normals_of_the_input(
        self, points: np.ndarray, truth: np.ndarray,
    ) -> None:
        """Else, they would give away the side of the surface."""
        with_normals = repsr.initial_normal(cloud(points, truth), "estimate")
        without = repsr.initial_normal(cloud(points), "estimate")
        np.testing.assert_allclose(with_normals, without)

    def test_visibility_is_outward(
        self, points: np.ndarray, truth: np.ndarray,
    ) -> None:
        """The points are seen from outside."""
        normals = repsr.initial_normal(cloud(points), "visibility")
        assert outward(normals, truth) > NEARLY_ALL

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
            assert outward(normals[side], truth[side]) > NEARLY_ALL

    def test_estimate_far_from_the_origin(self, points: np.ndarray) -> None:
        """The same normals as near the origin."""
        near, far = (repsr.initial_normal(
            cloud(points + shift), "estimate") for shift in (0, 1e6))
        np.testing.assert_allclose(np.abs((near * far).sum(1)), 1, atol=0.01)

    def test_unknown_method(self, points: np.ndarray) -> None:
        """Another method is an error."""
        with pytest.raises(ValueError, match="Unknown initialization method"):
            repsr.initial_normal(cloud(points), "unknown")


class TestInwardNormals:
    """The side of the normals which are given to ``psr``."""

    @pytest.mark.parametrize("shift", [0.0, 1e4])
    def test_closed_surface(self, shift: float) -> None:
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
            assert not normals_point_inward(points + shift, normals)
            assert normals_point_inward(points + shift, -normals)

    def test_open_surface(self) -> None:
        """Which side is inside is not known: they are never turned around."""
        x, y = np.random.default_rng(0).uniform(-1, 1, (2, 3000))
        points = np.stack([x, y, 0.2 * np.sin(5 * x)], 1)
        normals = np.stack([-np.cos(5 * x), 0 * x, np.ones_like(x)], 1)
        assert not normals_point_inward(points, normals)
        assert not normals_point_inward(points, -normals)
        assert not normals_point_inward(points, 0 * normals)
