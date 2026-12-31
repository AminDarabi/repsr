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
from collections import Counter
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from unittest import mock

import numpy as np
import open3d as o3d
import pytest
from scipy.ndimage import map_coordinates
from scipy.spatial import KDTree

import repsr
from repsr.bricks import _FIELD, CORNERS, NODES, SIDE, Bricks, cube
from repsr.fused import _limit_depth, _update_normals
from repsr.psr import (
    _cells,
    _fill,
    _hats,
    _interpolation,
    _Leaves,
    _Problem,
    _surface,
    _System,
)
from repsr.utility import (
    Boundary,
    InitMethod,
    estimate_noise,
    find_outliers,
    has_light_noise,
    in_threads,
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
    """Build the systems of all the depths, as ``psr`` by default."""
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

    @pytest.mark.parametrize("boundary", ["neumann", "dirichlet"])
    def test_memory(
        self, boundary: Boundary, points: np.ndarray, truth: np.ndarray,
    ) -> None:
        """Some numbers for every node: there is no matrix of a depth.

        Neither stored with the systems, nor written to solve one of them.
        """
        solve, written = _System.solve, []

        def traced(system: _System, *args: object) -> None:
            tracemalloc.reset_peak()
            before = tracemalloc.get_traced_memory()[0]
            solve(system, *args)
            written.append((tracemalloc.get_traced_memory()[1] - before) /
                           (NODES * system.bricks.n))

        tracemalloc.start()
        with (mock.patch("repsr.utility._THREADS", 1),   # always the same peak
              mock.patch.object(_System, "solve", traced)):
            problem = systems(
                points, depth=8, point_weight=2.0, boundary=boundary)
            stored = tracemalloc.get_traced_memory()[0]
            problem.solve(problem.sums(truth), 1e-3, 100)
        tracemalloc.stop()
        nodes = NODES * sum(bricks.n for bricks in problem.bricks)
        most = 100   # bytes per node; the 27 values of a matrix are 108
        assert stored < most * nodes
        assert len(written) == len(problem.systems)
        assert max(written) < most

    def test_one_thread(self, points: np.ndarray, truth: np.ndarray) -> None:
        """The number of threads does not change any bit of the result."""
        with mock.patch("repsr.utility._THREADS", 2):   # also on one core
            several = repsr.poisson_reconstruction(points, truth)
        with mock.patch("repsr.utility._THREADS", 1):
            one = repsr.poisson_reconstruction(points, truth)
        for a, b in zip(several, one, strict=True):
            np.testing.assert_array_equal(a, b)

    def test_no_new_threads(
        self, points: np.ndarray, truth: np.ndarray,
    ) -> None:
        """When the main thread has ended, a pool takes no new work."""
        expected = repsr.poisson_reconstruction(points, truth)
        pool = ThreadPoolExecutor(2)
        pool.shutdown()
        with (mock.patch("repsr.utility._THREADS", 2),   # also on one core
              mock.patch("repsr.utility._pool", return_value=pool)):
            result = repsr.poisson_reconstruction(points, truth)
        for a, b in zip(result, expected, strict=True):
            np.testing.assert_array_equal(a, b)

    def test_a_thread_does_not_start(self) -> None:
        """An error: the pool has the work already, and could do it too."""
        done = []
        with (
            mock.patch("repsr.utility._THREADS", 2),
            mock.patch("repsr.utility._pool",
                       return_value=ThreadPoolExecutor(2)),
            mock.patch("threading.Thread.start",
                       side_effect=RuntimeError("can't start new thread")),
            pytest.raises(RuntimeError, match="new thread"),
        ):
            in_threads(done.append, range(3))
        assert not done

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
                   "boundary": "neumann", **more}
        with (
            mock.patch(solver, side_effect=InterruptedError) as called,
            pytest.raises(InterruptedError),
        ):
            function(cloud(points), **options)
        assert options.items() <= called.call_args.kwargs.items()

    def test_options_of_psr(
        self, points: np.ndarray, truth: np.ndarray,
    ) -> None:
        """They reach its systems."""
        options = {"depth": 7, "full_depth": 4, "samples_per_node": 2.0,
                   "point_weight": 4.0, "scale": 1.3, "k_area": 12,
                   "boundary": "neumann"}
        with (
            mock.patch("repsr.psr._Problem",
                       side_effect=InterruptedError) as called,
            pytest.raises(InterruptedError),
        ):
            repsr.poisson_reconstruction(points, truth, **options)
        assert called.call_args.kwargs == options

    def test_options_of_the_solver(
        self, points: np.ndarray, truth: np.ndarray,
    ) -> None:
        """They reach every solve, which stops after ``cg_iters`` products."""
        with mock.patch.object(_Problem, "solve", autospec=True,
                               side_effect=_Problem.solve) as called:
            repsr.poisson_reconstruction(
                points, truth, cg_tol=0.1, cg_iters=7)
            repsr.fused_iterative_reconstruction(
                cloud(points), max_iter=1, cg_tol=0.1, cg_iters=7)
        assert [call.args[2:] for call in called.call_args_list] == \
            3 * [(0.1, 7)]
        problem = systems(
            points, depth=7, point_weight=2.0, boundary="neumann")
        with mock.patch.object(_System, "product", autospec=True,
                               side_effect=_System.product) as product:
            problem.solve(problem.sums(truth), 0.0, 7)
        depths = Counter(id(call.args[0]) for call in product.call_args_list)
        assert max(depths.values()) == called.call_args.args[-1]

    def test_normals_of_the_samples(
        self, points: np.ndarray, truth: np.ndarray,
    ) -> None:
        """The mean directions of the normals of the points in a cell."""
        length = np.random.default_rng(0).uniform(0.1, 10, (len(points), 1))
        with (
            mock.patch.object(
                _Problem, "solve", side_effect=InterruptedError) as solve,
            pytest.raises(InterruptedError),
        ):
            repsr.poisson_reconstruction(points, length * truth, depth=4)
        problem = systems(
            points, depth=4, point_weight=2.0, boundary="dirichlet")
        expected = problem.sums(truth)
        assert len(expected) < len(points) / 2
        expected /= np.linalg.norm(expected, axis=1, keepdims=True)
        np.testing.assert_allclose(solve.call_args.args[0], expected)

    @both_functions
    @pytest.mark.parametrize(("options", "updates"), [
        ({"max_iter": 2, "threshold": 0.0}, 2), ({"threshold": 3.0}, 1)])
    def test_end_of_the_loop(
        self, function: Reconstruction, options: dict[str, float],
        updates: int, points: np.ndarray,
    ) -> None:
        """After ``max_iter`` updates, or at the first one below ``threshold``.

        A normal changes by 2 at most. The last mesh has the last update.
        """
        meshes, normals = function(cloud(points), depth=5, **options)
        assert len(meshes) == updates + 1
        assert not np.allclose(normals[-1], normals[-2], atol=1e-3)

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

    def test_densities_for_more_samples(
        self, points: np.ndarray, truth: np.ndarray,
    ) -> None:
        """The depth where a cell has ``samples_per_node`` samples."""
        densities = repsr.poisson_reconstruction(
            points, truth, samples_per_node=6.0)[2]
        cell = 6 * 4 * np.pi ** 2 * MAJOR * MINOR / len(points)
        size = 1.1 * np.ptp(points, axis=0).max()
        assert np.median(densities) == pytest.approx(
            np.log2(size / np.sqrt(cell)), abs=0.1)

    @pytest.mark.parametrize("k", [4, 16])
    def test_area_of_the_neighbours(self, k: int, points: np.ndarray) -> None:
        """The one of the disc to the neighbour ``k_area``."""
        problem = systems(points, depth=8, point_weight=2.0, k_area=k,
                          boundary="neumann")
        radius = KDTree(points).query(points, [k + 1])[0] / problem.size
        np.testing.assert_allclose(
            problem.area, 1.5 * problem.sums(np.pi * radius ** 2 / k)[:, 0])

    def test_area_of_the_points(self) -> None:
        """The areas of all the points are the one of the torus."""
        problem = systems(torus(4000)[0], depth=8, point_weight=2.0,
                          boundary="neumann")
        area = problem.area.sum() / 1.5 * problem.size ** 2
        assert area == pytest.approx(
            4 * np.pi ** 2 * MAJOR * MINOR, rel=0.03)

    def test_iso_value(self) -> None:
        """The average at the points, also where a cell has many of them."""
        points, normals = uneven_torus(3000)
        problem = systems(points, depth=4, point_weight=2.0,
                          boundary="neumann")
        assert len(problem.samples) < len(points) / 2
        total = problem.solve(problem.sums(normals), 1e-3, 100)[-1]
        values = _interpolation(problem.bricks[-1], *_hats(
            problem.bricks[-1], problem.samples)) @ total.ravel()
        assert problem.iso == pytest.approx(
            values[problem.group].mean(), rel=1e-6)

    def test_only_the_directions_of_the_normals_count(
        self, points: np.ndarray, truth: np.ndarray,
    ) -> None:
        """Also for very short or long ones, and all of them together."""
        expected, triangles, _ = repsr.poisson_reconstruction(points, truth)
        length = 10.0 ** np.random.default_rng(0).uniform(
            -200, 200, len(points))
        vertices, same, _ = repsr.poisson_reconstruction(
            points, truth * length[:, None])
        np.testing.assert_array_equal(same, triangles)
        np.testing.assert_allclose(vertices, expected, atol=1e-6)

    @pytest.mark.parametrize("value", [0.0, np.nan, np.inf])
    def test_no_normals(self, value: float, points: np.ndarray) -> None:
        """Normals which are zero or not finite have no direction."""
        with pytest.raises(ValueError, match="zero or not finite"):
            repsr.poisson_reconstruction(points, np.full_like(points, value))

    @pytest.mark.parametrize("value", [np.nan, np.inf])
    def test_some_normals_are_not_finite(
        self, value: float, points: np.ndarray, truth: np.ndarray,
    ) -> None:
        """One component is enough: they count as null ones."""
        bad, null = truth.copy(), truth.copy()
        bad[::10, 0], null[::10] = value, 0
        for a, b in zip(*(repsr.poisson_reconstruction(
                points, normals, depth=6) for normals in (bad, null)),
                strict=True):
            np.testing.assert_array_equal(a, b)

    def test_many_points_in_a_cell(self) -> None:
        """They are one sample: at their centroid, with a normal of length 1.

        A small depth, and noise which their average reduces.
        """
        points, normals = torus(20000)
        noise = np.random.default_rng(0).normal(size=points.shape)
        x, y, z = repsr.poisson_reconstruction(
            points + 0.02 * noise, normals, depth=4)[0].T
        # of the vertices: the triangles are large
        distance = np.abs(np.hypot(np.hypot(x, y) - MAJOR, z) - MINOR)
        assert distance.mean() == pytest.approx(0, abs=0.006)

    @pytest.mark.parametrize("function", [
        lambda points, **options: repsr.poisson_reconstruction(
            points, points + 1, **options),
        lambda points, **options: repsr.iterative_poisson_reconstruction(
            cloud(points), **options),
        lambda points, **options: repsr.fused_iterative_reconstruction(
            cloud(points), **options)])
    def test_no_cube(
        self, function: Callable[..., object], points: np.ndarray,
    ) -> None:
        """A cube has a size, and all the points are in it.

        Also a cube of noisy points, whose size limits the depth.
        """
        moved = np.random.default_rng(0).normal(size=points.shape)
        for scale in (0.9, 0, -1, np.nan):
            for some in (points, points + NOISE * moved):
                with pytest.raises(ValueError, match="scale below 1"):
                    function(some, scale=scale)
        points[0, 0] = np.nan
        for wrong in (points, points[1:] * 1e80, points[1:] * 1e200,
                      points[1:2], points[1:2].repeat(20, 0)):
            with pytest.raises(
                    ValueError,
                    match="at one place, too far apart or not finite"):
                function(wrong)
        function(points[1:], scale=1, depth=3)   # the box of the points

    def test_no_cube_for_a_given_noise(self, points: np.ndarray) -> None:
        """The depth comes from the size of the cube and from the noise."""
        with pytest.raises(ValueError, match="at one place"):
            repsr.fused_iterative_reconstruction(
                cloud(points[:1].repeat(20, 0)), noise=NOISE)

    @both_functions
    def test_depth_below_zero(
        self, function: Reconstruction, points: np.ndarray,
        truth: np.ndarray,
    ) -> None:
        """It is an error, and not the depth 0."""
        with pytest.raises(ValueError, match="depth below 0"):
            function(cloud(points), depth=-1)
        with pytest.raises(ValueError, match="depth below 0"):
            repsr.poisson_reconstruction(points, truth, depth=-1)

    @both_functions
    def test_one_sample(
        self, function: Reconstruction, points: np.ndarray,
    ) -> None:
        """Its first normal can be any one: a random point is there too."""
        normals = function(
            cloud(points), depth=0, init_method="heuristic", seed=0)[1]
        np.testing.assert_allclose(np.linalg.norm(normals[-1], axis=1), 1)

    @pytest.mark.parametrize("n", [3999, 4001])
    def test_one_normal_per_point(self, n: int, points: np.ndarray) -> None:
        """Else the normals belong to other points."""
        with pytest.raises(ValueError, match=f"4000 points, but {n} normals"):
            repsr.poisson_reconstruction(points, torus(n)[1])

    def test_tolerance_of_zero(
        self, points: np.ndarray, truth: np.ndarray,
    ) -> None:
        """The solver stops where single precision does, at 1e-5."""
        (vertices, triangles, _), (others, _, _) = (
            repsr.poisson_reconstruction(
                points, truth, cg_tol=tolerance, cg_iters=1000)
            for tolerance in (0.0, 1e-5))
        np.testing.assert_array_equal(vertices, others)
        check_closed(vertices, triangles)
        assert volume(vertices, triangles) == pytest.approx(1, abs=0.01)

    def test_very_dense_parts(self) -> None:
        """Their areas, and all the numbers of the solver, are very small."""
        rng = np.random.default_rng(1)
        centers = rng.normal(size=(40, 3))
        centers /= np.linalg.norm(centers, axis=1, keepdims=True)
        points = np.repeat(centers, 20, axis=0)
        vertices, triangles, _ = repsr.poisson_reconstruction(
            points + 1e-12 * rng.normal(size=points.shape), points, depth=6)
        check_closed(vertices, triangles)

    def test_largest_depth(
        self, points: np.ndarray, truth: np.ndarray,
    ) -> None:
        """There are no deeper cells than the ones of depth 20."""
        for a, b in zip(*(repsr.poisson_reconstruction(
                points, truth, depth=depth) for depth in (20, 70)),
                strict=True):
            np.testing.assert_array_equal(a, b)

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
        # the first normals are the initial ones, of the samples
        assert np.isin(result[1][0], repsr.initial_normal(
            cloud(points), "random", seed)).all()
        # stopped by the threshold, not by the 30 iterations
        check(result, truth, most=20)

    def test_black_box_visibility(
        self, points: np.ndarray, truth: np.ndarray,
    ) -> None:
        """The default initial normals: converges in a few iterations."""
        result = repsr.iterative_poisson_reconstruction(cloud(points))
        check(result, truth, most=8)

    @both_functions
    def test_samples_are_cells(
        self, function: Reconstruction, points: np.ndarray,
    ) -> None:
        """The points in a cell of the finest depth are one sample.

        They get the same votes, and count as one of the nearest ``k``.
        """
        normals = function(cloud(points), depth=3)[1][-1]
        low, high = points.min(0), points.max(0)
        unit = (points - (low + high) / 2) / (1.1 * np.max(high - low)) + 0.5
        _, first, group = np.unique(
            (8 * unit).astype(int), axis=0, return_index=True,
            return_inverse=True)
        assert len(first) < len(points) / 5
        np.testing.assert_array_equal(normals[first][group.ravel()], normals)

    @pytest.mark.parametrize(
        "options", [{"depth": 4, "scale": 1.3}, {"depth": 70}])
    def test_samples_are_centroids(
        self, options: dict[str, float], points: np.ndarray,
    ) -> None:
        """The black box starts with the samples of its solver."""
        with (
            mock.patch("repsr.ipsr.initial_normal",
                       side_effect=InterruptedError) as called,
            pytest.raises(InterruptedError),
        ):
            repsr.iterative_poisson_reconstruction(cloud(points), **options)
        samples = np.asarray(called.call_args.args[0].points)
        problem = systems(
            points, point_weight=2.0, boundary="dirichlet", **options)
        distances, order = KDTree(samples).query(
            problem.origin + problem.size * problem.samples)
        np.testing.assert_allclose(distances, 0, atol=1e-9)
        np.testing.assert_array_equal(np.sort(order), np.arange(len(samples)))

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
        for few in (points[:8], points[:4], CORNERS.astype(float), square,
                    square * [1, 0, 0]):
            meshes, normals = function(
                cloud(few), max_iter=2, depth=4, seed=0)
            assert len(meshes) == len(normals)
            assert normals[-1].shape == few.shape
            assert np.isfinite(normals[-1]).all()

    @pytest.mark.parametrize("scale", [1.1, 2.0])
    def test_two_points(self, scale: float) -> None:
        """With the same normal: a plane, which cuts the whole domain.

        They are splatted at depth 0.
        """
        up = np.array([0, 0, 1])
        vertices, triangles, _ = repsr.poisson_reconstruction(
            np.eye(2, 3), [up, up], scale=scale, boundary="neumann")
        np.testing.assert_allclose(vertices @ up, 0, atol=1e-6)
        a, b, c = np.moveaxis(vertices[triangles], 1, 0)
        area = np.cross(b - a, c - a).sum(0) / 2
        np.testing.assert_allclose(area, scale ** 2 * up, atol=1e-5)

    def test_a_few_points_vote_on_their_side(self) -> None:
        """A normal update needs votes of one side: k = 10 of 8 points."""
        corners = CORNERS.astype(float)
        normals = repsr.fused_iterative_reconstruction(cloud(corners))[1]
        assert outward(normals[-1], corners - 0.5) > NEARLY_ALL

    @both_functions
    def test_few_samples_vote_on_their_side(
        self, function: Reconstruction, points: np.ndarray, truth: np.ndarray,
    ) -> None:
        """The same with 100 points, and with 4000 in a few cells."""
        few, normals = torus(100, seed=1)
        assert outward(function(cloud(few))[1][-1], normals) > NEARLY_ALL
        result = function(cloud(points), depth=2)
        assert outward(result[1][-1], truth) > NEARLY_ALL

    @pytest.mark.parametrize("copies", [2, 20])
    def test_copies_of_points(self, copies: int) -> None:
        """They count once, also when there are more of them than k_area."""
        points, normals = torus(1000)
        several = np.repeat(
            np.arange(1000), np.where(points[:, 0] > 0, copies, 1))
        for a, b in zip(*(repsr.poisson_reconstruction(
                points[i], normals[i]) for i in (several, np.arange(1000))),
                strict=True):
            np.testing.assert_allclose(a, b, atol=1e-5)
        for function in (repsr.iterative_poisson_reconstruction,
                         repsr.fused_iterative_reconstruction):
            check(function(cloud(points[several])), normals[several],
                  error=2e-3, most=FEW)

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
    def test_solved_again(self, boundary: Boundary) -> None:
        """The surface of ``psr``, from systems which had other normals before.

        Uneven sampling: several depths. With all the triangles, as in the loop
        of the fused solver.
        """
        points, normals = uneven_torus(4000)
        vertices, triangles, _ = repsr.poisson_reconstruction(
            points, normals, depth=20, point_weight=10.0,
            cg_tol=1e-6, cg_iters=1000, boundary=boundary,
            fewer_triangles=False)
        problem = systems(
            points, depth=20, point_weight=10.0, boundary=boundary)
        assert len(problem.count) == len(points)
        for samples in (normals[::-1], normals):
            others, faces = problem.surface(problem.solve(
                problem.sums(samples), 1e-6, 1000), fewer_triangles=False)
        np.testing.assert_array_equal(faces, triangles)
        # single precision: far below the finest cell, which is 0.024 wide
        np.testing.assert_allclose(
            others * problem.size + problem.origin, vertices, atol=5e-5)

    def test_solved_from_the_last_solution(
        self, points: np.ndarray, truth: np.ndarray,
    ) -> None:
        """With the same normals there is nothing left to do.

        The tolerance is relative to the right-hand side, not to what is left.
        """
        problem = systems(
            points, depth=7, point_weight=2.0, boundary="dirichlet")
        normals = problem.sums(truth)
        problem.solve(normals, 1e-4, 1000)
        with mock.patch.object(_System, "product", autospec=True,
                               side_effect=_System.product) as product:
            problem.solve(normals, 1e-3, 1000)
        # one gives what the last solution leaves
        assert product.call_count <= len(problem.systems)

    @pytest.mark.parametrize("seed", [0, 1, 2])
    def test_black_box_neumann(
        self, seed: int, points: np.ndarray, truth: np.ndarray,
    ) -> None:
        """The solver leaves the sign of the normals free: fixed at the end."""
        result = repsr.iterative_poisson_reconstruction(
            cloud(points), init_method="random", seed=seed,
            boundary="neumann")
        check(result, truth, most=31)

    @both_functions
    @pytest.mark.parametrize("lowest", [-1.0, 0.0])
    def test_inside_out(
        self, function: Reconstruction, lowest: float, points: np.ndarray,
        truth: np.ndarray,
    ) -> None:
        """With "neumann" the sign of the normals is free: fixed at the end.

        From normals which point inward, the loop ends inside out. For all the
        points, and for the upper half of them: an open surface.
        """
        def inward(x: o3d.geometry.PointCloud, **_: object) -> np.ndarray:
            return -repsr.initial_normal(x, "visibility")

        part = points[:, 2] > lowest
        with (mock.patch("repsr.ipsr.initial_normal", inward),
              mock.patch("repsr.fused.initial_normal", inward)):
            meshes, normals = function(cloud(points[part]), boundary="neumann")
        before, after = (
            volume(mesh.vertices, mesh.triangles) for mesh in meshes[-2:])
        assert before < 0 < after
        assert outward(normals[-1], truth[part]) > NEARLY_ALL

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
        found = estimate_noise(points + noise * moved)
        assert found == pytest.approx(noise, rel=0.12)
        assert found == estimate_noise(points + noise * moved)

    def test_estimate_noise_of_integers(self, noisy: np.ndarray) -> None:
        """The squares of these coordinates overflow."""
        whole = (1e6 * noisy).astype(np.int32)
        assert estimate_noise(whole) == pytest.approx(1e6 * NOISE, rel=0.12)

    def test_estimate_noise_of_too_few_neighbours(
        self, noisy: np.ndarray,
    ) -> None:
        """They often cannot tell it from a surface."""
        assert estimate_noise(noisy, neighbors=12) == pytest.approx(
            NOISE, rel=0.2)
        with pytest.raises(ValueError, match="neighbors below 12: 11"):
            estimate_noise(noisy, neighbors=11)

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
        # with more noise they can look like one layer: only the visible side
        # counts. In half of such clouds they do not: a lower estimate
        rng = np.random.default_rng(0)
        both = hollow(*torus(20000), 0.25, rng)
        both += 0.08 * rng.normal(size=(20000, 3))
        assert estimate_noise(both) / 0.08 == pytest.approx(0.8, abs=0.5)

    @pytest.mark.parametrize(("n", "factor"), [(9999, 1.4), (10000, 1.0)])
    def test_estimate_too_little_noise(self, n: int, factor: float) -> None:
        """The balls are too large for it, and one side alone shows none.

        Two hollow tori side by side. Only in a small cloud the balls are
        large enough to be wrong.
        """
        rng = np.random.default_rng(2)
        distance = 2 * np.pi * np.sqrt(MAJOR * MINOR / 2500)
        both = hollow(*torus(5000), 4 * distance, rng)
        both = np.concatenate([both, both + np.array([4, 0, 0])])
        both += 0.4 * distance * rng.normal(size=both.shape)
        both = both[:n]
        found = estimate_noise(both, closed=False)
        assert found > 0
        assert estimate_noise(both) == pytest.approx(found / factor)

    def test_estimate_noise_of_a_wall_with_many_points(self) -> None:
        """The visibility of a part of the points can mix up its sides."""
        rng, noise = np.random.default_rng(0), 0.01
        wall = rng.uniform(-1, 1, (60000, 3))
        wall[:, 2] = np.where(wall[:, 2] > 0, 0.015, -0.015)
        wall += noise * rng.normal(size=wall.shape)
        assert estimate_noise(wall) / noise == pytest.approx(0.5, abs=0.1)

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
        points = np.c_[rng.uniform(-1, 1, (8000, 2)), np.zeros(8000)]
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

    @pytest.mark.parametrize("n", [300, 3000, 30000])
    def test_light_noise(self, n: int) -> None:
        """Noise of 0.3 times the distance between the points, not of 0.1."""
        x, normals = torus(n)
        distance = 2 * np.pi * np.sqrt(MAJOR * MINOR / n)
        moved = distance * np.random.default_rng(1).normal(size=x.shape)
        found = [has_light_noise(x + noise * moved, normals)
                 for noise in (0, 0.1, 0.3, 0.6)]
        assert found == [False, False, True, True]

    def test_limits_of_light_noise(self) -> None:
        """Noise of 0.21 times the distance between the points, not of 0.17."""
        x, normals = torus(10000)
        distance = 2 * np.pi * np.sqrt(MAJOR * MINOR / len(x))
        moved = distance * np.random.default_rng(1).normal(size=x.shape)
        assert not has_light_noise(x + 0.17 * moved, normals)
        assert has_light_noise(x + 0.21 * moved, normals)

    @pytest.mark.parametrize(("part", "found"), [(0.4, True), (0.6, False)])
    def test_light_noise_and_fine_detail(
        self, part: float, *, found: bool,
    ) -> None:
        """Half of the patches need similar normals, else it is detail."""
        x, normals = torus(3000)
        rng = np.random.default_rng(1)
        distance = 2 * np.pi * np.sqrt(MAJOR * MINOR / len(x))
        rough = x[:, 0] < np.quantile(x[:, 0], part)
        normals[rough] *= rng.choice([-1, 1], (rough.sum(), 1))
        x += 0.3 * distance * rng.normal(size=x.shape)
        assert has_light_noise(x, normals) == found

    def test_no_light_noise(self, points: np.ndarray) -> None:
        """Edges, thin walls and points without normals are no noise."""
        rng = np.random.default_rng(0)
        face = rng.integers(3, size=4000)
        normals = np.eye(3)[face] * rng.choice([-1, 1], (4000, 1))
        box = rng.uniform(-1, 1, (4000, 3))
        box[normals != 0] = normals[normals != 0]
        assert not has_light_noise(box, normals)
        wall = rng.uniform(-1, 1, (4000, 3))
        normals = np.sign(wall) * [0, 0, 1]
        for distance in (0.02, 0.04, 0.08):   # of the two sides
            wall[:, 2] = distance / 2 * normals[:, 2]
            assert not has_light_noise(wall, normals)
        # both sides point up in a part of the wall: wrong first normals
        wall[:, 2], part = 0.02 * normals[:, 2], -0.4
        normals[wall[:, 0] < part, 2] = 1
        assert not has_light_noise(wall, normals)
        assert not has_light_noise(points[:10], np.ones((10, 3)))
        points = points[:3000] + 0.02 * rng.normal(size=(3000, 3))
        for _ in range(40):
            normals = rng.normal(size=points.shape)
            normals /= np.linalg.norm(normals, axis=1, keepdims=True)
            assert not has_light_noise(points, normals)

    @pytest.mark.parametrize(("n", "noise", "options", "expected"), [
        (10000, 0.0, {}, 10.0),
        (10000, 0.3, {}, 2.0),
        (10000, 0.3, {"point_weight": 1.0}, 1.0),
        (10000, 0.3, {"final_point_weight": 4.0}, 4.0),
        (10000, 0.3, {"noise": 0.0}, 10.0),
        (9999, 0.3, {}, 10.0),
        (10000, 0.6, {"depth": 5}, 10.0),
    ])
    def test_light_noise_changes_the_final_mesh(
        self, n: int, noise: float, options: dict[str, float], expected: float,
    ) -> None:
        """Only its screening weight: the depth stays the same.

        Not for few points, and not when the cells hold several of them.
        """
        points = torus(n)[0]
        moved = np.random.default_rng(1).normal(size=points.shape)
        distance = 2 * np.pi * np.sqrt(MAJOR * MINOR / len(points))
        with mock.patch("repsr.fused._Problem", wraps=_Problem) as problem:
            repsr.fused_iterative_reconstruction(
                cloud(points + noise * distance * moved), **options)
        built = [call.kwargs for call in problem.call_args_list]
        assert {used["depth"] for used in built} == {options.get("depth", 10)}
        assert built[-1]["point_weight"] == expected

    def test_light_noise_of_the_last_normals(self) -> None:
        """The first ones are often wrong on thin walls."""
        with mock.patch("repsr.fused.has_light_noise",
                        return_value=False) as asked:
            normals = repsr.fused_iterative_reconstruction(
                cloud(torus(10000)[0]), max_iter=2)[1]
        # one for every sample, and one for every point
        np.testing.assert_array_equal(
            np.unique(asked.call_args.args[1], axis=0),
            np.unique(normals[-1], axis=0))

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

    @pytest.mark.parametrize("copies", [2, 20])
    def test_copies_of_outliers(
        self, copies: int, points: np.ndarray, stray: np.ndarray,
    ) -> None:
        """A copy at the same place is no neighbour: they are still alone."""
        x = np.concatenate([points, stray])
        np.testing.assert_array_equal(
            find_outliers(np.tile(x, (copies, 1))),
            np.tile(find_outliers(x), copies))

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

    def test_depth_of_a_noise(self) -> None:
        """The cells are at least 1.6 times as wide as the noise."""
        x = np.array([[0.0, 0, 0], [1, 0.5, 0.2]])
        for scale in (1.0, 2.0):
            widest = scale / 2 ** 5 / 1.6   # the noise for cells of depth 5
            for noise, depth in ((0.99 * widest, 5), (1.01 * widest, 4)):
                assert _limit_depth(x, noise, 10, scale, closed=True) == (
                    noise, depth, depth + 1)
        assert _limit_depth(x, 9.0, 10, 1.0, closed=True) == (9.0, 1, 2)

    def test_progress_bar(
        self, points: np.ndarray, stray: np.ndarray,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        """It shows the depth, the noise and the number of outliers."""
        x, asked = np.concatenate([points[:4000], stray[:300]]), 10
        outliers = find_outliers(x)
        finest = systems(x[~outliers], depth=asked, point_weight=10.0,
                         boundary="dirichlet").finest
        assert finest < asked
        for noise, found in ((0.0, f"depth {finest}"),
                             (0.05, "depth 5, noise 0.05")):
            repsr.fused_iterative_reconstruction(
                cloud(x), depth=asked, max_iter=1, noise=noise)
            shown = capsys.readouterr().err
            assert f"{found}, {outliers.sum()} outliers:" in shown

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

    @pytest.mark.parametrize("noise", [-0.05, np.nan, np.inf])
    def test_wrong_noise(self, noise: float, points: np.ndarray) -> None:
        """It is the size of a distance, or 0."""
        with pytest.raises(ValueError, match="noise not a number"):
            repsr.fused_iterative_reconstruction(cloud(points), noise=noise)

    @pytest.mark.parametrize(("options", "expected"), [
        ({}, [(5, 10.0), (6, 2.0)]),
        ({"point_weight": 1.0}, [(5, 1.0), (6, 1.0)]),
        ({"final_point_weight": 4.0}, [(5, 10.0), (6, 4.0)]),
        ({"boundary": "neumann"}, [(5, 10.0), (6, 2.0)]),
        ({"noise": NOISE}, [(5, 10.0), (6, 2.0)]),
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

    @staticmethod
    def random_octree(
        rng: np.random.Generator, value: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Vertices and links of a surface, for the ``value`` at 17^3 nodes."""
        finest = 4
        leaves, cells = [], CORNERS
        sizes = np.zeros((17, 17, 17), dtype=np.int64)   # 0 outside
        for d in range(1, finest + 1):
            split = rng.random(len(cells)) < (0.5 if d < finest else 0)
            size = 1 << (finest - d)
            lower = cells[~split] * size
            for x, y, z in lower:
                sizes[x:x + size, y:y + size, z:z + size] = size
            leaves.append((lower, np.full(len(lower), size)))
            cells = (cells[split][:, None] * 2 + CORNERS).reshape(-1, 3)
        # the finest ones first
        lower, size = map(np.concatenate, zip(*leaves[::-1], strict=True))
        corners = lower[:, None] + CORNERS * size[:, None, None]
        return _surface(
            _Leaves(lower, size, value[tuple(np.moveaxis(corners, -1, 0))]),
            lambda cells: sizes[tuple(np.moveaxis(cells, -1, 0))])

    @pytest.mark.parametrize("seed", range(10))
    def test_random_octrees(self, seed: int) -> None:
        """Neighbours of any depths, and any signs at the corners, or zero."""
        rng = np.random.default_rng(seed)
        value = rng.normal(size=(17, 17, 17))
        value[::2, ::3] = 0
        for side in (0, -1):   # outside on the border of the domain
            value[side] = value[:, side] = value[:, :, side] = -1
        surface = self.random_octree(rng, value)
        for fewer in (False, True):
            check_closed(*_fill(*surface, fewer_triangles=fewer))

    @pytest.mark.parametrize("seed", range(10))
    def test_open_at_the_border(self, seed: int) -> None:
        """A surface which the domain cuts is open there, and only there."""
        rng, border = np.random.default_rng(seed), 16
        surface = self.random_octree(rng, rng.normal(size=(17, 17, 17)))
        for fewer in (False, True):
            vertices, triangles = _fill(*surface, fewer_triangles=fewer)
            edges = {*map(tuple, triangles[:, [0, 1, 1, 2, 2, 0]].reshape(
                -1, 2).tolist())}
            assert len(edges) == triangles.size   # once in every direction
            ends = vertices[[(a, b) for a, b in edges if (b, a) not in edges]]
            assert len(ends) > 0
            assert np.all(np.any(
                np.all((ends == 0) | (ends == border), axis=1), axis=1))

    def test_an_outlier_in_a_corner(self) -> None:
        """Its splat, refined, reaches far out of the domain.

        It must not pile up on the border: there would be another surface.
        """
        points, normals = torus(1000)
        check_closed(*repsr.poisson_reconstruction(
            np.append(points, [[2, 2, 2]], axis=0),
            np.append(normals, [[-1, -1, -1]], axis=0),
            boundary="neumann")[:2])

    @pytest.mark.parametrize("boundary", ["neumann", "dirichlet"])
    def test_one_value_per_corner(self, boundary: Boundary) -> None:
        """Whatever the leaf, bit by bit, also at the nodes in no brick.

        The nodes on the border (Dirichlet) are in no brick, or not free.
        """
        points, normals = uneven_torus(1000)
        problem = systems(points, depth=9, point_weight=2.0, scale=1.0,
                          boundary=boundary)
        totals = problem.solve(problem.sums(normals), 1e-3, 100)
        with mock.patch("repsr.psr._surface", wraps=_surface) as called:
            problem.surface(totals, fewer_triangles=True)
        lower, size, values = called.call_args.args[0]
        corners = lower[:, None] + CORNERS * size[:, None, None]
        _, first, node = np.unique(
            corners.reshape(-1, 3), axis=0, return_index=True,
            return_inverse=True)
        np.testing.assert_array_equal(
            values.ravel(), values.ravel()[first][node.ravel()])
        border = np.any(corners % (1 << problem.finest) == 0, axis=2)
        zero = values[border] == -np.float32(problem.iso)
        assert zero.size > 0
        assert zero.all() == (boundary == "dirichlet")

    @pytest.mark.parametrize("fewer", [False, True])
    def test_random_functions(self, *, fewer: bool) -> None:
        """On an octree of the solver, for random values at all its nodes."""
        problem = systems(uneven_torus(2000)[0], depth=8, point_weight=2.0,
                          boundary="dirichlet")
        rng, totals = np.random.default_rng(0), []
        for bricks in problem.bricks:
            values = bricks.zeros()
            values[:, :-1] = rng.normal(size=(NODES, bricks.n))
            bricks.cut(values)   # zero on the border
            total = bricks.around(values, slice(None, bricks.n))
            totals.append(total + bricks.prolong(totals[-1]) if totals
                          else total)
        problem.iso = 0.5
        check_closed(*problem.surface(totals, fewer_triangles=fewer))

    @pytest.mark.parametrize("boundary", ["neumann", "dirichlet"])
    def test_fewer_triangles(self, boundary: Boundary) -> None:
        """The same surface with half of the triangles, without new holes."""
        (vertices, triangles, _), (others, fewer, densities) = (
            repsr.poisson_reconstruction(
                *uneven_torus(1500), boundary=boundary, **options)
            for options in ({"fewer_triangles": False}, {}))
        assert len(fewer) / len(triangles) == pytest.approx(0.5, abs=0.03)
        check_closed(others, fewer)
        assert volume(others, fewer) == pytest.approx(
            volume(vertices, triangles), abs=1e-3)
        assert volume(others, fewer) == pytest.approx(1, abs=0.015)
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
        links = np.arange(4 * len(u))   # the others are in no polygon
        links[4 * u] = 4 * v
        vertices, triangles = _fill(
            np.concatenate([one, two]), links, fewer_triangles=True)
        np.testing.assert_allclose(vertices[len(u):], [two.mean(0)])
        np.testing.assert_array_equal(triangles, [
            [1, 2, 0], [2, 3, 0],
            *([a, b, len(u)] for a, b in zip(u[4:], v[4:], strict=True))])

    @pytest.mark.parametrize("fewer", [False, True])
    def test_no_surface(self, *, fewer: bool) -> None:
        """There is nothing to fill."""
        for part in _fill(np.empty((0, 3)), np.empty(0, dtype=np.int64),
                          fewer_triangles=fewer):
            assert part.shape == (0, 3)

    def test_deep_octree(self) -> None:
        """A tiny torus beside the other one: leaves of depth 16."""
        points, normals = torus(1500)
        tiny, place = 1e-3, 2.0
        both = np.concatenate([points, [place, 0, 0] + tiny * points])
        vertices, triangles, _ = repsr.poisson_reconstruction(
            both, np.tile(normals, (2, 1)), depth=20)
        check_closed(vertices, triangles)
        part = vertices[triangles[:, 0], 0] > place - 2 * tiny
        assert volume(vertices, triangles[part]) / tiny ** 3 == pytest.approx(
            1, abs=0.05)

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
            # at most a sixteenth of the points get a vote (k = 50 of 60)
            for i in np.argsort(distance)[:min(k, 3)]:
                expected[i] += np.cross(b - a, c - a) / (
                    distance[i] if weighted else 1)
        voted = np.any(expected != 0, axis=1)
        expected[~voted] = start[~voted]
        expected /= np.linalg.norm(expected, axis=1, keepdims=True)
        np.testing.assert_allclose(_update_normals(
            start, (vertices, triangles), KDTree(points), k,
            weighted=weighted), expected, atol=1e-4)
        # the black box, with this surface at every iteration: its samples are
        # the points, in another order
        with (
            mock.patch("repsr.ipsr.poisson_reconstruction",
                       return_value=(vertices, triangles, None)),
            mock.patch("repsr.ipsr.initial_normal",
                       side_effect=lambda samples, **_: start[
                           KDTree(points).query(samples.points)[1]]),
        ):
            normals = repsr.iterative_poisson_reconstruction(
                cloud(points), max_iter=2, k_neighbors=k,
                weighted=weighted)[1]
        np.testing.assert_allclose(normals[1], expected, atol=1e-4)

    @pytest.mark.parametrize("weighted", [False, True])
    def test_votes_in_the_fused_loop(self, *, weighted: bool) -> None:
        """The loop updates the normals from its surface, with its options.

        Every point is a sample of its own, in cells which are this small.
        """
        points, k = torus(1000)[0], 3
        meshes, normals = repsr.fused_iterative_reconstruction(
            cloud(points), depth=20, max_iter=1, k_neighbors=k,
            weighted=weighted)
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

    def test_a_closed_piece_keeps_the_normals(self) -> None:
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
        # the black box, with the sphere alone
        with (
            mock.patch("repsr.ipsr.poisson_reconstruction", return_value=(
                vertices, triangles[:-1], None)),
            mock.patch("repsr.ipsr.initial_normal", return_value=normals),
        ):
            result = repsr.iterative_poisson_reconstruction(
                cloud(samples), max_iter=1)[1]
        np.testing.assert_allclose(result[1], result[0])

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


class TestBricks:
    """The grids of the solver, in bricks of 8^3 nodes."""

    @pytest.fixture
    def grids(self) -> tuple[Bricks, Bricks]:
        """Give the complete ones of the depths 3 and 4.

        With Neumann boundary conditions: the border of the domain is a part
        of them.
        """
        coarse = Bricks(3, None, None, "neumann")
        return coarse, Bricks(4, None, coarse, "neumann")

    @staticmethod
    def function(bricks: Bricks) -> tuple[np.ndarray, np.ndarray]:
        """Give a random function: on the grid, and as values of the bricks."""
        res = bricks.res
        grid = np.random.default_rng(0).normal(size=3 * [res + 1])
        values = bricks.zeros()
        values.reshape(-1)[bricks.place(cube(range(res + 1)))] = grid.ravel()
        return grid, values

    def test_energy(self, grids: tuple[Bricks, Bricks]) -> None:
        """The stiffness matrix gives the integral of ``|grad u|^2``.

        The function is linear along every axis in a cell: two points of a
        Gauss quadrature are enough.
        """
        bricks, energy = grids[1], 0
        grid, values = self.function(bricks)
        points = 0.5 + np.array([[-1], [1]]) / np.sqrt(12)
        for axis in range(3):
            slope = np.moveaxis(np.diff(grid, axis=axis), axis, 0) * bricks.res
            for _ in range(2):   # along the two other axes
                a, b = (np.moveaxis(slope, -1, 0)[s]
                        for s in (np.s_[:-1], np.s_[1:]))
                slope = (a[None] + points[..., None, None] * (b - a)[None])
                slope = slope.reshape(-1, *a.shape[1:])
            energy += np.mean(slope ** 2)
        system = _System(bricks, np.empty((0, 3)), np.empty(0), None)
        product = bricks.zeros()
        system.product(values, product)
        # the product is zero outside the domain
        assert np.sum(values * product) == pytest.approx(energy, rel=1e-5)

    @pytest.mark.parametrize("first", [0, 16])
    def test_some_of_the_bricks(
        self, grids: tuple[Bricks, Bricks], first: int,
    ) -> None:
        """The matrix is a part of the one of the complete grid.

        Also at both ends of the domain, where the outside is a mirror image.
        """
        rng = np.random.default_rng(0)
        some = Bricks(5, first + rng.integers(0, 16, (12, 3)), grids[1],
                      "neumann")
        nodes = cube(range(33))
        nodes = nodes[some.number(nodes >> 3) < some.n]
        function, products = rng.normal(size=len(nodes)), []
        for bricks in (some, Bricks(5, None, grids[1], "neumann")):
            values, product = bricks.zeros(), bricks.zeros()
            values.reshape(-1)[bricks.place(nodes)] = function
            _System(bricks, np.empty((0, 3)), np.empty(0), None).product(
                values, product)
            products.append(product.reshape(-1)[bricks.place(nodes)])
        np.testing.assert_allclose(*products, atol=1e-6)

    @pytest.mark.parametrize("boundary", ["neumann", "dirichlet"])
    def test_active(self, boundary: Boundary) -> None:
        """Near the samples are the unknowns and the screening of a depth."""
        problem = systems(uneven_torus(1000)[0], depth=8, full_depth=3,
                          point_weight=2.0, boundary=boundary)
        level = -np.log(problem.area / problem.count) / np.log(4)
        border = int(boundary == "dirichlet")   # no unknowns there
        for d in range(4, problem.finest + 1):
            bricks, system = problem.bricks[d], problem.systems[d]
            cells = _cells(problem.samples[level > d - 1], bricks.res)
            # within two cells: from c - 2 to c + 2, with the corners to c + 3
            region, corners = (
                {*map(tuple, (cells[:, None] + cube(range(-2, last))).reshape(
                    -1, 3))} for last in (3, 4))
            nodes = cube(range(SIDE))[:, None] + SIDE * bricks.ijk
            free = nodes[np.isfinite(system.diagonal[:, :-1])]
            assert {*map(tuple, free)} == {
                node for node in corners
                if min(node) >= border and max(node) <= bricks.res - border}
            held = np.array([
                cell in region for cell in
                map(tuple, _cells(problem.samples, bricks.res))])
            assert np.sum(system.root_weights ** 2) == pytest.approx(
                2 * problem.area.sum() * bricks.res *
                problem.count[held].sum() / problem.count.sum(), rel=1e-5)
        assert not held.all()

    @pytest.mark.parametrize("boundary", ["neumann", "dirichlet"])
    def test_iso_value(self, boundary: Boundary) -> None:
        """The mean of the function at the samples, summed over the depths."""
        points, normals = uneven_torus(1000)
        problem = systems(points, depth=8, full_depth=3, point_weight=2.0,
                          boundary=boundary)
        problem.solve(problem.sums(normals), 1e-3, 100)
        chi = np.zeros(len(problem.samples))
        for bricks, system in zip(
                problem.bricks, problem.systems, strict=True):
            nodes = cube(range(SIDE))[:, None] + SIDE * bricks.ijk
            inside = np.all((nodes >= 0) & (nodes <= bricks.res), axis=2)
            grid = np.zeros(3 * [bricks.res + 1])
            grid[tuple(nodes[inside].T)] = system.x[:, :-1][inside]
            chi += map_coordinates(
                grid, problem.samples.T * bricks.res, order=1)
        assert problem.iso == pytest.approx(
            np.average(chi, weights=problem.count), rel=1e-6)

    @pytest.mark.parametrize("boundary", ["neumann", "dirichlet"])
    def test_outside(self, boundary: Boundary) -> None:
        """The cells around the bricks which are not in the domain."""
        problem = systems(uneven_torus(1000)[0], depth=8, full_depth=3,
                          scale=1.0, point_weight=2.0, boundary=boundary)
        for bricks in problem.bricks:
            cells = _FIELD.nodes[:, None] + SIDE * bricks.ijk
            outside = np.any((cells < 0) | (cells >= bricks.res), axis=2)
            assert outside.any()
            np.testing.assert_array_equal(
                np.sort(bricks.beyond), np.flatnonzero(outside))

    @pytest.mark.parametrize("boundary", ["neumann", "dirichlet"])
    def test_diagonal(self, boundary: Boundary) -> None:
        """It is the one of the matrix, also on the border of the domain."""
        problem = systems(torus(3000)[0], depth=5, scale=1.0, point_weight=2.0,
                          boundary=boundary)
        bricks, system = problem.bricks[-1], problem.systems[-1]
        diagonal = system.diagonal.reshape(-1)
        for place in np.random.default_rng(0).choice(
                np.flatnonzero(np.isfinite(diagonal)), 30):
            values, product = bricks.zeros(), bricks.zeros()
            values.reshape(-1)[place] = 1
            system.product(values, product)
            assert product.reshape(-1)[place] == pytest.approx(
                diagonal[place], rel=1e-5)

    def test_screening_of_a_constant(self) -> None:
        """The weight of all the points, times ``2^d`` at the depth d.

        For the function x, times its mean at the points: a cell has their
        centroid.
        """
        problem = systems(torus(3000)[0], depth=6, full_depth=6,
                          point_weight=4.0, samples_per_node=2.0,
                          boundary="neumann")
        mean = np.average(problem.samples[:, 0], weights=problem.count)
        for bricks, system in zip(
                problem.bricks, problem.systems, strict=True):
            nodes = cube(range(SIDE))[:, None] + SIDE * bricks.ijk
            for function, expected in (
                    (1, 1), (nodes[..., 0] / bricks.res, mean)):
                values, product = bricks.zeros(), bricks.zeros()
                values[:, :-1] = function
                system.product(values, product)
                assert product.sum() == pytest.approx(
                    4 * problem.area.sum() * bricks.res * expected, rel=1e-4)

    def test_screening_alone(self) -> None:
        """Without normals, the function is 1/2 everywhere, at every depth."""
        points, normals = torus(3000)
        problem = systems(points, depth=6, point_weight=10.0,
                          boundary="neumann")
        for total in problem.solve(0 * problem.sums(normals), 1e-5, 1000):
            np.testing.assert_allclose(total[:NODES], 0.5, atol=1e-3)

    def test_between_depths(self, grids: tuple[Bricks, Bricks]) -> None:
        """The same function on the finer grid."""
        coarse, fine = grids
        _, values = self.function(coarse)
        coarse.mirror(values)
        around = coarse.around(values, slice(None, coarse.n))
        finer = fine.prolong(around)
        x = np.random.default_rng(1).random((100, 3))
        np.testing.assert_allclose(
            _interpolation(fine, *_hats(fine, x)) @ finer.ravel(),
            _interpolation(coarse, *_hats(coarse, x)) @ around.ravel(),
            atol=1e-5)


class TestRightHandSide:
    """The right-hand sides of the linear systems."""

    @pytest.mark.parametrize("depth", [1, 2, 4])
    def test_of_a_constant(self, depth: int) -> None:
        """Summed over the nodes, ``<grad phi, V>`` is ``<grad 1, V> = 0``.

        Also with samples on the border of the domain.
        """
        points, normals = torus(3000)
        problem = systems(points, depth=depth, full_depth=depth, scale=1.0,
                          point_weight=2.0, boundary="neumann")
        for values in problem.right_hand_sides(problem.sums(normals)):
            size = np.abs(values).sum()
            assert size > 0
            assert values.sum() / size == pytest.approx(0, abs=1e-4)
        for bricks, (_, matrix) in zip(
                problem.bricks, problem.splats, strict=True):
            cells = cube(range(SIDE))[:, None] + SIDE * bricks.ijk
            outside = np.any((cells < 0) | (cells >= bricks.res), axis=2)
            assert outside.any()
            assert not matrix.sum(axis=1).reshape(NODES, -1)[:, :-1][
                outside].any()

    def test_sparse_samples_at_the_border(self) -> None:
        """Of a much finer grid: the sums are zero there too."""
        rng = np.random.default_rng(0)
        points = np.concatenate([rng.random((60, 3)),
                                 0.5 + 0.03 * rng.random((3000, 3))])
        problem = systems(points, depth=6, full_depth=6, scale=1.0,
                          point_weight=2.0, boundary="neumann")
        assert len(problem.splats[-1][0]) > 0
        for values in problem.right_hand_sides(
                rng.normal(size=problem.samples.shape)):
            assert values.sum() / np.abs(values).sum() == pytest.approx(
                0, abs=1e-5)

    def test_depths_of_the_splats(self) -> None:
        """Where a cell has 1.5 points, between the two nearest depths."""
        problem = systems(uneven_torus(3000)[0], depth=8, scale=1.5,
                          point_weight=2.0, boundary="neumann")
        whole, depth = np.zeros((2, len(problem.samples)))
        for d, (index, matrix) in enumerate(problem.splats):
            part = matrix.sum(axis=0) / 8 ** d
            whole[index] += part
            depth[index] += d * part
        np.testing.assert_allclose(whole, 1, rtol=1e-5)
        np.testing.assert_allclose(4 ** -depth, problem.area / problem.count,
                                   rtol=1e-4)

    def test_of_the_coordinates(self) -> None:
        """``<grad x, V>`` is the integral of ``V_x``: the sum of the vectors.

        In a domain which is large enough for all of their splats. They are
        on two depths.
        """
        problem = systems(torus(3000)[0], depth=6, full_depth=6, scale=1.5,
                          point_weight=2.0, boundary="neumann")
        assert min(len(index) for index, _ in problem.splats[-2:]) > 0
        vectors = np.random.default_rng(0).random(problem.samples.shape)
        for bricks, values in zip(
                problem.bricks, problem.right_hand_sides(vectors),
                strict=True):
            x = cube(range(SIDE))[:, None] + SIDE * bricks.ijk
            np.testing.assert_allclose(np.einsum(
                "nb,nbi->i", values[:, :-1], x / bricks.res),
                vectors.sum(0), rtol=1e-4)

    def test_inside_the_domain(self) -> None:
        """The boundary condition matters only at the nodes on the border.

        Also for wide splats of sparse samples, which reach over it.
        """
        points, normals = uneven_torus(1000)
        problems = [systems(
            points, depth=8, full_depth=3, scale=1.0, point_weight=2.0,
            boundary=boundary) for boundary in ("dirichlet", "neumann")]
        for one, other, values, expected in zip(
                *(problem.bricks for problem in problems),
                *(problem.right_hand_sides(problem.sums(normals))
                  for problem in problems), strict=True):
            nodes = cube(range(SIDE))[:, None] + SIDE * one.ijk
            inside = np.all((nodes > 0) & (nodes < one.res), axis=2)
            np.testing.assert_allclose(
                values[:, :-1][inside],
                expected[:, other.number(one.ijk)][inside],
                atol=1e-6 * np.abs(expected).max())

    def test_on_the_active_nodes(self) -> None:
        """The same as with complete depths.

        Every depth has the splats of the coarser ones in a large enough
        region.
        """
        points, truth = torus(3000)
        active, complete = (systems(
            points, depth=6, full_depth=full_depth, point_weight=10.0,
            boundary="neumann") for full_depth in (2, 6))
        normals = active.sums(truth)
        assert active.bricks[-1].n < complete.bricks[-1].n
        for one, values, other, expected in zip(
                active.bricks, active.right_hand_sides(normals),
                complete.bricks, complete.right_hand_sides(normals),
                strict=True):
            np.testing.assert_allclose(
                values[:, :-1], expected[:, other.number(one.ijk)],
                atol=1e-6 * np.abs(expected).max())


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
        np.testing.assert_array_equal(normals, repsr.initial_normal(
            cloud(points), "visibility", most=most))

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

    def test_heuristic(self) -> None:
        """Towards the nearest of some points in the box, whatever its place.

        Here the points are on the box. The nearest of them has nearly the same
        normal.
        """
        rng = np.random.default_rng(0)
        box, truth = rng.uniform(-1, 1, (3000, 3)), np.zeros((3000, 3))
        side = np.arange(3000), rng.integers(0, 3, 3000)
        box[side] = truth[side] = rng.choice([-1.0, 1.0], 3000)
        normals = repsr.initial_normal(cloud(box + 100), "heuristic", seed=0)
        assert outward(normals, truth) == 0
        near, alike = KDTree(box).query(box, 2)[1][:, 1], 0.8
        assert np.einsum("ij,ij->i", normals, normals[near]).mean() > alike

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

    def test_visibility_of_open3d(self, points: np.ndarray) -> None:
        """The same visible points as with its hidden point removal."""
        low, high = points.min(0), points.max(0)
        unit = (points - (low + high) / 2) / (high - low).max()
        expected = np.zeros_like(unit)
        for view in cube(range(-1, 2)) * 1.5:
            if view.any():
                visible = np.asarray(
                    cloud(unit).hidden_point_removal(view, 100.0)[1])
                rays = view - unit[visible]
                expected[visible] += rays / np.linalg.norm(
                    rays, axis=1, keepdims=True)
        length = np.linalg.norm(expected, axis=1)
        seen = length > 0
        np.testing.assert_allclose(
            repsr.initial_normal(cloud(points), "visibility")[seen],
            expected[seen] / length[seen, None], atol=1e-9)

    def test_visibility_of_a_flat_cloud(self) -> None:
        """Every point is seen from every view, also from its plane."""
        x = np.random.default_rng(0).random((500, 3)) - 0.5
        x[:, 2] = 0
        x[:2, :2] = [[-0.5, -0.5], [0.5, 0.5]]   # the size of the cloud is 1
        views = 1.5 * cube(range(-1, 2))
        rays = views[views.any(1), None] - x
        expected = np.sum(
            rays / np.linalg.norm(rays, axis=2, keepdims=True), axis=0)
        np.testing.assert_allclose(
            repsr.initial_normal(cloud(x), "visibility"),
            expected / np.linalg.norm(expected, axis=1, keepdims=True),
            atol=1e-9)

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

    def test_copies_of_points(self) -> None:
        """They count once: the area of 17 copies would be 0."""
        points, truth = (np.repeat(x, 17, axis=0) for x in torus(1000))
        assert not normals_point_inward(points, truth)
        assert normals_point_inward(points, -truth)

    @pytest.mark.parametrize(("n", "size"), [
        (3, 3), (30, 3), (300, 3), (30, 6), (50, 6), (300, 30)])
    def test_outliers(self, n: int, size: float) -> None:
        """A few points far from the others do not decide.

        Not all of these numbers are found and left out.
        """
        for seed in range(5):
            points, truth = torus(3000, seed)
            rng = np.random.default_rng(seed)
            points = np.concatenate([
                points, rng.uniform(-size, size, (n, 3))])
            for sign in (1, -1):
                normals = np.concatenate([
                    sign * truth, rng.normal(size=(n, 3))])
                assert normals_point_inward(points, normals) == (sign < 0)

    def test_a_dense_cavity(self) -> None:
        """A hollow ball, with ten times as many points on its inner side."""
        normals = np.random.default_rng(0).normal(size=(11000, 3))
        normals /= np.linalg.norm(normals, axis=1, keepdims=True)
        points = np.concatenate([normals[:1000], 0.8 * normals[1000:]])
        normals[1000:] *= -1
        assert not normals_point_inward(points, normals)
        assert normals_point_inward(points, -normals)

    def test_open_surface(self) -> None:
        """Which side is inside is not known: they are not turned around.

        They would be in the second one, a valley, without its slope.
        """
        x, y = np.random.default_rng(0).uniform(-1, 1, (2, 3000))
        for z, slope in ((0.2 * np.sin(5 * x), np.cos(5 * x)),
                         (x ** 2 + x, 2 * x + 1)):
            points = np.stack([x, y, z], 1)
            normals = np.stack([-slope, 0 * x, np.ones_like(x)], 1)
            assert not normals_point_inward(points, normals)
            assert not normals_point_inward(points, -normals)
            assert not normals_point_inward(points, 0 * normals)
