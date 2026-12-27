# Copyright (c) 2024-2026 Amin Darabi
# SPDX-License-Identifier: BSD-2-Clause
#
# This project started as a course project (IFT6113, Université de Montréal,
# Fall 2024) and has been developed further since then.
"""Iterative Poisson surface reconstruction.

This module provides a function to perform iterative Poisson surface
reconstruction on a given point cloud. The function iteratively estimates
the normals of the points and reconstructs the surface using the Poisson
reconstruction algorithm. The function returns a list of meshes and normals
for each iteration.

Example:
-------
The following example demonstrates how to use the function to perform \
iterative Poisson surface reconstruction on a given point cloud.

>>> import open3d as o3d
>>> import repsr
>>> # Load the point cloud
>>> points = o3d.io.read_point_cloud("bunny.ply")
>>> # Perform iterative Poisson surface reconstruction
>>> meshes, normals = repsr.iterative_poisson_reconstruction(points)
>>> # Show the final mesh
>>> o3d.visualization.draw_geometries([meshes[-1]])

"""

import argparse
from typing import get_args

import numpy as np
import open3d as o3d
import scipy as sp
import tqdm

from repsr._solver import _SolverCLI
from repsr.psr import poisson_reconstruction
from repsr.utility import (
    Boundary,
    InitMethod,
    calculate_surfaces_normals,
    calculate_triangle_centroids,
    initial_normal,
    signed_volume,
)


# every option of the method is a parameter, given by its name
def iterative_poisson_reconstruction(  # noqa: PLR0913
    points: o3d.geometry.PointCloud,
    *,
    max_iter: int = 30,
    depth: int = 10,
    k_neighbors: int = 10,
    threshold: float = 0.175,
    init_method: InitMethod = "visibility",
    weighted: bool = False,
    point_weight: float = 10.0,
    final_point_weight: float | None = None,
    scale: float = 1.1,
    seed: int | None = None,
    boundary: Boundary = "dirichlet",
    stop_fraction: float = 0.001,
    fewer_cells: bool = False,
) -> tuple[list[o3d.geometry.TriangleMesh], list[np.ndarray]]:
    """Do Iterative Poisson surface reconstruction.

    iPSR around the Poisson solver of :mod:`repsr.psr`, used as a black box:
    every iteration reconstructs the surface from scratch.

    Parameters
    ----------
    points : o3d.geometry.PointCloud
        Input point cloud (not modified; its normals are not used)
    max_iter : int, optional
        Maximum number of iterations, by default 30
    depth : int, optional
        Depth of the Poisson octree, by default 10
    k_neighbors : int, optional
        Number of neighbors to consider, by default 10
    threshold : float, optional
        The iterations stop when the average of the largest normal changes
        (see ``stop_fraction``) is below it, by default 0.175 (as iPSR)
    init_method : {"random", "estimate", "heuristic", "visibility"}, optional
        Method to estimate initial normals, by default "visibility" (the
        one of iPSR; with random normals some runs do not converge)
    weighted : bool, optional
        Divide the face normals by their distance to the points
    point_weight : float, optional
        Screening weight of the Poisson reconstruction, by default 10
        (the value used by the original iPSR)
    final_point_weight : float, optional
        Screening weight of the final reconstruction only, by default None
        (the same as ``point_weight``). For noisy points: a lower one, e.g.
        2, gives a smoother and more accurate surface from the same normals
        (iPSR, section 6.2); on clean points it loses detail
    scale : float, optional
        Ratio between the reconstruction cube and the bounding box of the
        points, by default 1.1
    seed : int, optional
        Seed of the initial normals, by default None (not reproducible)
    boundary : {"dirichlet", "neumann"}, optional
        Boundary condition of :func:`repsr.psr.poisson_reconstruction`, by
        default "dirichlet" (as iPSR: the outside is outside, and the loop
        also converges from random normals); "neumann" leaves the global sign
        of the normals free, and is for open surfaces which span the points,
        e.g. a terrain. Start from ``init_method="estimate"`` then
    stop_fraction : float, optional
        Part of the points, the ones whose normals change the most, over which
        the stopping rule averages, by default 0.001 (0.1%, as iPSR). With a
        larger one the iterations stop earlier: 0.01 is faster with about the
        same result, much larger ones often stop too early
    fewer_cells : bool, optional
        Parameter of :func:`repsr.psr.poisson_reconstruction`

    Returns
    -------
    tuple[list[o3d.geometry.TriangleMesh], list[np.ndarray]]
        The mesh of every iteration and the normals it was reconstructed
        from; the last mesh is reconstructed with the final normals, with
        about half as many triangles, and oriented outward (with the "neumann"
        boundary, the solver leaves the global sign of the normals free)

    """
    if not 0 < stop_fraction <= 1:
        error_message = f"stop_fraction not in (0, 1]: {stop_fraction}"
        raise ValueError(error_message)
    positions = np.asarray(points.points)
    # a copy: the point cloud of the caller is left untouched
    cloud = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(positions))
    current = initial_normal(cloud, method=init_method, seed=seed)
    kd_tree = sp.spatial.KDTree(positions)
    # added to the distances when weighted, whatever the unit of the points
    epsilon = 1e-6 * scale * np.ptp(positions, axis=0).max()

    def reconstruct(
        normals: np.ndarray, weight: float = point_weight, *,
        last: bool = False,
    ) -> o3d.geometry.TriangleMesh:
        vertices, triangles, _ = poisson_reconstruction(
            positions, normals, depth=depth, point_weight=weight,
            scale=scale, boundary=boundary, densities=False,
            fewer_cells=fewer_cells, fewer_triangles=last,
        )
        return o3d.geometry.TriangleMesh(
            o3d.utility.Vector3dVector(vertices),
            # Open3D stores int32; int64 is over 100 times slower to convert
            o3d.utility.Vector3iVector(triangles.astype(np.int32)),
        )

    meshes = []
    normals = []

    for _ in tqdm.tqdm(range(max_iter)):

        mesh = reconstruct(current)
        meshes.append(mesh)
        normals.append(current)

        # with most of the points, the votes of all the sides cancel out
        k = min(k_neighbors, max(len(positions) // 2, 1))

        surfaces_normals = calculate_surfaces_normals(mesh)
        distances, neighbors = kd_tree.query(
            calculate_triangle_centroids(mesh), k, workers=-1,
        )

        if k == 1:
            neighbors = neighbors[:, None]
            distances = distances[:, None]

        # every face votes for its nearest samples with its normal, divided by
        # the distance when weighted
        divisor = distances + epsilon if weighted else \
            np.ones_like(distances)
        # filled, not stacked: bincount returns integers when there is no face
        new_normals = np.empty((len(positions), 3))
        for i in range(3):
            new_normals[:, i] = np.bincount(
                neighbors.ravel(),
                (surfaces_normals[:, None, i] / divisor).ravel(),
                len(positions),
            )

        # a sample keeps its normal when it gets no vote, or votes which cancel
        # out: the normals of a small closed piece of surface around a noisy
        # sample sum to zero, and what is left is rounding. Relative to the
        # size of the votes, as that depends on the unit of the points
        votes = np.linalg.norm(surfaces_normals, axis=1)[:, None] / divisor
        total = np.bincount(
            neighbors.ravel(), votes.ravel(), len(positions))
        # large (k numbers per face): not kept during the next reconstruction
        del distances, neighbors, divisor, votes
        unchanged = np.linalg.norm(new_normals, axis=1) <= 1e-9 * total
        new_normals[unchanged] = current[unchanged]

        new_normals = new_normals / np.linalg.norm(
            new_normals, axis=1,
        )[:, None]

        # iPSR: the average of the largest normal changes (0.1% of them)
        change = np.linalg.norm(new_normals - current, axis=1)
        top = np.sort(change)[-int(np.ceil(len(change) * stop_fraction)):]
        current = new_normals
        if top.mean() < threshold:
            break

    # final reconstruction with the final normals (iPSR, Algorithm 1)
    mesh = reconstruct(
        current,
        point_weight if final_point_weight is None else final_point_weight,
        last=True,
    )
    if signed_volume(mesh.vertices, mesh.triangles) < 0:
        # inside out: Neumann does not fix the global sign of the normals
        current = -current
        mesh.triangles = o3d.utility.Vector3iVector(
            np.asarray(mesh.triangles)[:, ::-1],
        )
    meshes.append(mesh)
    normals.append(current)

    return meshes, normals


class IPSR(_SolverCLI):
    """iPSR around the NumPy Poisson solver, used as a black box."""

    function = staticmethod(iterative_poisson_reconstruction)

    @classmethod
    def parser_handler(cls, parser: argparse.ArgumentParser) -> None:
        """Add the arguments of the iterations of iPSR."""
        super().parser_handler(parser)

        parser.add_argument(
            "--init",
            dest="init_method",
            type=str, default=cls.default("init_method"),
            choices=get_args(InitMethod),
            help="Method to estimate initial normals; visibility is the one "
            "of iPSR, hidden point removal from 26 viewpoints; use estimate "
            "for open surfaces (default: %(default)s)",
        )

        parser.add_argument(
            "--max-iter", "-i",
            type=int, default=cls.default("max_iter"),
            help="Maximum number of iterations (default: %(default)s)",
        )
        parser.add_argument(
            "--k-neighbors", "-k",
            type=int, default=cls.default("k_neighbors"),
            help="Number of neighbors to consider (default: %(default)s)",
        )
        parser.add_argument(
            "--threshold",
            type=float, default=cls.default("threshold"),
            help="Threshold for convergence, on the mean of the largest "
            "normal changes, see --stop-fraction (default: %(default)s)",
        )
        parser.add_argument(
            "--stop-fraction",
            type=float, default=cls.default("stop_fraction"),
            help="Part of the normals, the ones which change the most, which "
            "--threshold looks at, from 0 to 1. A larger one stops earlier: "
            "0.01 is faster than the 0.001 of iPSR with about the same "
            "result, much larger ones often stop too early "
            "(default: %(default)s)",
        )

        parser.add_argument(
            "--final-point-weight", "-fpw",
            type=float, default=cls.default("final_point_weight"),
            help="Screening weight of the final mesh only; for noisy points, "
            "a lower one than the point weight, e.g. 2 (default: the point "
            "weight; for fused, at most 2 when it finds noise)",
        )
        parser.add_argument(
            "--weighted", "-w",
            action="store_true", default=cls.default("weighted"),
            help="Use weighted normal updating in the reconstruction",
        )

        parser.add_argument(
            "--save-iters", "-s",
            action="store_true",
            help="Save intermediate iterations meshes and normals",
        )

        parser.add_argument(
            "--seed",
            type=int, default=cls.default("seed"),
            help="Seed of the random and heuristic initial normals "
            "(default: not reproducible)",
        )

    @classmethod
    def main(cls, args: argparse.Namespace) -> int:
        """Reconstruct the input point cloud, save and plot the results."""
        points = cls.load(args)
        meshes, normals = cls.function(points, **cls.keywords(args))
        cls.save(args, points, meshes, normals)
        cls.plot(args, points, meshes, normals)
        return 0
