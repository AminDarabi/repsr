# This file is developed by Amin Darabi as part of the project of
# the course "Geometric Modeling and shape analysis" (IFT6113) at the
# Université de Montréal (UdeM) in Fall 2024.
"""
Regression tests on an analytic torus, whose surface and normals are known.

Run with ``python -m unittest discover -s tests`` (or with pytest).
"""

import unittest
from unittest import mock

import numpy as np
import open3d as o3d

import repsr
from repsr.utility import signed_volume

MAJOR, MINOR = 1.0, 0.4
DIAGONAL = float(np.linalg.norm([2 * (MAJOR + MINOR)] * 2 + [2 * MINOR]))
VOLUME = 2 * np.pi ** 2 * MAJOR * MINOR ** 2


def torus(n: int, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Samples of the torus, uniform in area, and their outward normals."""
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


def cloud(points: np.ndarray, normals: np.ndarray | None = None):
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
    return float((np.einsum('ij,ij->i', normals, truth) > 0).mean())


class TorusTest(unittest.TestCase):
    """The reconstructions of a torus of 4000 points."""

    @classmethod
    def setUpClass(cls):
        cls.points, cls.truth = torus(4000)

    def check(self, meshes, normals, error=1e-3):
        """A correctly oriented, accurate result."""
        self.assertEqual(len(meshes), len(normals))
        self.assertGreater(outward(normals[-1], self.truth), 0.99)
        mesh = meshes[-1]
        self.assertGreater(signed_volume(mesh.vertices, mesh.triangles), 0)
        self.assertLess(surface_error(mesh), error)

    def test_poisson_with_exact_normals(self):
        vertices, triangles, _ = repsr.poisson_reconstruction(
            self.points, self.truth, depth=7, point_weight=10.0)
        mesh = o3d.geometry.TriangleMesh(
            o3d.utility.Vector3dVector(vertices),
            o3d.utility.Vector3iVector(triangles))
        self.assertLess(surface_error(mesh), 5e-4)
        self.assertAlmostEqual(
            signed_volume(vertices, triangles) / VOLUME, 1.0, delta=0.01)

    def test_fused(self):
        meshes, normals = repsr.fused_iterative_reconstruction(
            cloud(self.points))
        self.check(meshes, normals)
        self.assertLess(len(meshes), 25)

    def test_fused_from_random_normals(self):
        # the outside is fixed by the boundary: no need of good first normals
        for seed in (0, 1):
            with self.subTest(seed=seed):
                meshes, normals = repsr.fused_iterative_reconstruction(
                    cloud(self.points), init_method='random', seed=seed)
                self.check(meshes, normals)
                self.assertLess(len(meshes), 25)

    def test_fused_is_reproducible(self):
        # the default initial normals do not depend on a seed
        for options in ({}, {'init_method': 'random', 'seed': 3}):
            with self.subTest(options=options):
                first = repsr.fused_iterative_reconstruction(
                    cloud(self.points), **options)[1]
                second = repsr.fused_iterative_reconstruction(
                    cloud(self.points), **options)[1]
                self.assertEqual(len(first), len(second))
                np.testing.assert_allclose(first[-1], second[-1])

    def test_fused_watertight(self):
        meshes, normals = repsr.fused_iterative_reconstruction(
            cloud(self.points), seed=0, watertight=True)
        self.check(meshes, normals)
        self.assertTrue(meshes[-1].is_watertight())

    def test_final_point_weight(self):
        # another screening for the last mesh only: the same iterations and
        # normals, another final surface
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

    def test_black_box(self):
        # the solver leaves the sign of the normals free: fixed at the end
        for seed in (0, 1, 2):
            with self.subTest(seed=seed):
                meshes, normals = repsr.iterative_poisson_reconstruction(
                    cloud(self.points), init_method='random', seed=seed)
                # the first normals are the initial ones
                np.testing.assert_allclose(
                    normals[0], repsr.initial_normal(
                        cloud(self.points), 'random', seed))
                # stopped by the threshold, not by the 30 iterations
                self.assertLess(len(meshes), 31)
                self.check(meshes, normals)

    def test_black_box_visibility(self):
        # the default initial normals: converges in a few iterations
        meshes, normals = repsr.iterative_poisson_reconstruction(
            cloud(self.points))
        self.assertLess(len(meshes), 8)
        self.check(meshes, normals)

    def test_input_is_not_modified(self):
        for function in (repsr.iterative_poisson_reconstruction,
                         repsr.fused_iterative_reconstruction):
            with self.subTest(function=function.__name__):
                points = cloud(self.points, self.truth)
                function(points, max_iter=1, init_method='estimate', seed=0)
                np.testing.assert_array_equal(
                    np.asarray(points.points), self.points)
                np.testing.assert_array_equal(
                    np.asarray(points.normals), self.truth)

    def test_fewer_points_than_neighbors(self):
        meshes, normals = repsr.iterative_poisson_reconstruction(
            cloud(self.points[:8]), max_iter=1, depth=4, seed=0)
        self.assertEqual(len(meshes), len(normals))
        self.assertEqual(normals[-1].shape, (8, 3))


class SurfaceTest(unittest.TestCase):
    """The surfaces have no cracks between octree leaves of several depths."""

    def check_closed(self, vertices, triangles):
        """Every edge is in two faces, once in each direction."""
        self.assertGreater(len(triangles), 0)
        triangles = np.asarray(triangles, dtype=np.int64)
        ends = np.concatenate([triangles[:, [i, i - 1]] for i in range(3)])
        edges = np.sort(ends @ [len(vertices), 1])
        self.assertTrue(np.all(np.diff(edges) > 0))
        np.testing.assert_array_equal(
            edges, np.sort(ends @ [1, len(vertices)]))

    def test_random_octrees(self):
        # neighbours of any depths, and any signs at the corners
        from repsr import psr
        for seed in range(10):
            with self.subTest(seed=seed):
                rng = np.random.default_rng(seed)
                value = rng.normal(size=(17, 17, 17))
                for side in (0, -1):   # outside on the border of the domain
                    value[side] = value[:, side] = value[:, :, side] = -1
                leaves, values, cells = {}, {}, np.arange(8)
                for d in range(1, 5):
                    split = rng.random(len(cells)) < (0.5 if d < 4 else 0)
                    leaves[d] = np.sort(cells[~split])
                    corners = psr._decode(leaves[d], 1 << d)[:, None] + \
                        psr._CORNERS
                    values[d] = value[tuple(
                        np.moveaxis(corners << (4 - d), -1, 0))]
                    children = psr._decode(cells[split], 1 << d)[:, None] * 2 \
                        + psr._CORNERS
                    cells = psr._encode(children, 2 << d).ravel()
                self.check_closed(*psr._surface(leaves, values))

    def test_uneven_sampling(self):
        # a dense part: leaves of several depths
        dense, normals = torus(8000, seed=1)
        part = dense[:, 0] > 0.7
        points, truth = (np.concatenate(pair) for pair in zip(
            torus(1500), (dense[part], normals[part]), strict=True))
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
    """The normals of the samples without votes, or whose votes cancel out."""

    def test_a_mesh_without_faces_keeps_the_normals(self):
        from scipy.spatial import KDTree

        from repsr import fused
        points, truth = torus(50)
        empty = np.empty((0, 3)), np.empty((0, 3), dtype=np.int64)
        new = fused._update_normals(truth, *empty, KDTree(points), 10, False)
        np.testing.assert_allclose(new, truth)
        # the black box: a solver which finds no surface
        with mock.patch('repsr.ipsr.poisson_reconstruction',
                        return_value=(*empty, None)):
            meshes, normals = repsr.iterative_poisson_reconstruction(
                cloud(points))
        self.assertEqual(len(meshes[-1].triangles), 0)
        np.testing.assert_allclose(normals[-1], normals[0])

    def test_fused_keeps_the_normals_inside_a_closed_piece(self):
        from scipy.spatial import KDTree

        from repsr import fused
        # a small closed sphere around the first sample (k = 1: the only one
        # it votes for), an open triangle at the second one and nothing at
        # the third one
        sphere = o3d.geometry.TriangleMesh.create_sphere(0.01)
        vertices = np.asarray(sphere.vertices) + [0.1, 0.2, 0.3]
        triangle = np.array([[2.0, 0, 0], [2.1, 0, 0], [2.0, 0.1, 0]])
        triangles = np.concatenate([
            np.asarray(sphere.triangles), [np.arange(3) + len(vertices)]])
        vertices = np.concatenate([vertices, triangle])
        tree = KDTree([[0.1, 0.2, 0.3], [2.0, 0, 0], [9.0, 0, 0]])
        normals = np.eye(3)[[0, 1, 0]]
        new = fused._update_normals(
            normals, vertices, triangles, tree, 1, False)
        np.testing.assert_allclose(new, [[1, 0, 0], [0, 0, 1], [1, 0, 0]])

    def test_black_box_does_not_depend_on_the_unit(self):
        # a power of two: the same rounding
        points = torus(1000)[0]
        (_, normals), (_, small) = (repsr.iterative_poisson_reconstruction(
            cloud(points * unit), max_iter=2, depth=6, init_method='random',
            seed=0) for unit in (1.0, 2.0 ** -20))
        self.assertGreater(np.abs(normals[1] - normals[0]).max(), 0.1)
        np.testing.assert_allclose(small[1], normals[1], atol=1e-6)


class RightHandSideTest(unittest.TestCase):
    """The matrices giving the right-hand side of the fused solver."""

    def test_matrices_equal_the_reference(self):
        from repsr import fused, psr
        # uneven sampling: several splatting depths and adaptive depths
        dense = torus(4000, seed=1)[0]
        points = np.concatenate([torus(3000)[0], dense[dense[:, 0] > 0.5]])
        rng = np.random.default_rng(0)
        for boundary in ('dirichlet', 'neumann'):
            problem = fused._Problem(points, 8, 3, 1.5, 10.0, 1.1, 16, boundary)
            self.assertGreater(problem.finest, problem.full_depth + 1)
            for depth in range(problem.finest - 2, problem.finest + 1):
                with self.subTest(boundary=boundary, depth=depth):
                    _, positions, count, area, level = problem.stage(depth)
                    inward = rng.normal(size=(len(count), 3)) * area[:, None]
                    reference = problem.divergence(
                        depth, positions, inward, level)
                    fast = problem.right_hand_side(
                        depth, positions, level)(inward)
                    self.assertEqual(len(fast), depth + 1)
                    for d, (keys, values) in enumerate(reference):
                        nodes = problem.levels[d].dep.keys
                        index = psr._lookup(nodes, keys)
                        expected = np.bincount(
                            index[index >= 0], values[index >= 0],
                            minlength=len(nodes))
                        np.testing.assert_allclose(
                            fast[d], expected, rtol=1e-9,
                            atol=1e-12 * np.abs(expected).max(initial=1.0))


class InitialNormalTest(unittest.TestCase):
    """The initial normals."""

    @classmethod
    def setUpClass(cls):
        cls.points, cls.truth = torus(4000)

    def test_unit_length(self):
        for method in ('random', 'estimate', 'heuristic', 'visibility'):
            with self.subTest(method=method):
                normals = repsr.initial_normal(
                    cloud(self.points), method, seed=0)
                self.assertEqual(normals.shape, self.points.shape)
                np.testing.assert_allclose(
                    np.linalg.norm(normals, axis=1), 1.0)

    def test_seed(self):
        for method in ('random', 'heuristic'):
            with self.subTest(method=method):
                first, second, other = (repsr.initial_normal(
                    cloud(self.points), method, seed=s) for s in (5, 5, 6))
                np.testing.assert_array_equal(first, second)
                self.assertFalse(np.allclose(first, other))

    def test_random_is_uniform_on_the_sphere(self):
        normals = repsr.initial_normal(
            cloud(np.zeros((200000, 3))), 'random', seed=0)
        # uniform on the sphere: every coordinate is uniform in [-1, 1]
        self.assertLess(np.abs(normals.mean(0)).max(), 0.01)
        np.testing.assert_allclose((normals ** 2).mean(0), 1 / 3, atol=0.01)
        np.testing.assert_allclose(np.abs(normals).mean(0), 0.5, atol=0.01)

    def test_estimate_ignores_the_normals_of_the_input(self):
        with_normals = repsr.initial_normal(
            cloud(self.points, self.truth), 'estimate')
        without = repsr.initial_normal(cloud(self.points), 'estimate')
        np.testing.assert_allclose(with_normals, without)

    def test_visibility_is_outward(self):
        normals = repsr.initial_normal(cloud(self.points), 'visibility')
        self.assertGreater(outward(normals, self.truth), 0.99)

    def test_visibility_of_hidden_points(self):
        # a noisy sphere: about half of the points are hidden behind others,
        # and take the normal of the nearest point which is seen (one
        # direction for all of them points inward on one side)
        rng = np.random.default_rng(0)
        truth = rng.normal(size=(8000, 3))
        truth /= np.linalg.norm(truth, axis=1, keepdims=True)
        points = truth * (1 + 0.05 * rng.normal(size=(8000, 1)))
        normals = repsr.initial_normal(cloud(points), 'visibility')
        np.testing.assert_allclose(np.linalg.norm(normals, axis=1), 1.0)
        for side in (truth[:, 0] < 0, truth[:, 0] > 0):
            self.assertGreater(outward(normals[side], truth[side]), 0.99)

    def test_unknown_method(self):
        with self.assertRaises(ValueError):
            repsr.initial_normal(cloud(self.points), 'unknown')


if __name__ == '__main__':
    unittest.main()
