# Copyright (c) 2024-2026 Amin Darabi
# SPDX-License-Identifier: BSD-2-Clause
#
# This project started as a course project (IFT6113, Université de Montréal,
# Fall 2024) and has been developed further since then.
"""Base of the commands which reconstruct a surface from a point cloud.

The arguments common to all the reconstructions, and what they all do around
the reconstruction itself: read the point cloud, save and plot the results.

"""

import argparse
import inspect
import sys
from pathlib import Path
from typing import get_args

import numpy as np
import open3d as o3d

from ._cli import CLI
from .utility import Boundary


class _SolverCLI(CLI):
    """Base class of the reconstruction commands.

    A command runs ``function``: the defaults of its arguments are the
    defaults of the parameters of the function, shown by ``--help``.

    """

    function = None

    @classmethod
    def default(cls, name: str) -> object:
        """Return the default of a parameter of the function of the command."""
        return inspect.signature(cls.function).parameters[name].default

    @classmethod
    def keywords(cls, args: argparse.Namespace) -> dict:
        """Return the arguments which are parameters of the function."""
        names = inspect.signature(cls.function).parameters
        return {
            name: value for name, value in vars(args).items() if name in names
        }

    @classmethod
    def parser_handler(cls, parser: argparse.ArgumentParser) -> None:
        """Add the arguments common to all the reconstructions."""
        super().parser_handler(parser)
        parser.add_argument(
            "input",
            type=str,
            help="Path to the point cloud file",
        )
        parser.add_argument(
            "--output", "-o",
            type=str, default="out/",
            help="Path to output directory (default: %(default)s)",
        )
        parser.add_argument(
            "--depth",
            type=int, default=cls.default("depth"),
            help="Depth of the Poisson octree (default: %(default)s)",
        )
        parser.add_argument(
            "--point-weight", "-pw",
            type=float, default=cls.default("point_weight"),
            help="Screening weight of the Poisson reconstruction "
            "(default: %(default)s)",
        )
        parser.add_argument(
            "--scale",
            type=float, default=cls.default("scale"),
            help="Ratio between the reconstruction cube and the bounding box "
            "of the points (default: %(default)s)",
        )
        parser.add_argument(
            "--boundary",
            type=str, default=cls.default("boundary"),
            choices=get_args(Boundary),
            help="Boundary condition on the reconstruction cube: dirichlet "
            "closes the surface (psr turns inward normals around for it), "
            "neumann is for open surfaces which span the points, e.g. a "
            "terrain (default: %(default)s)",
        )
        parser.add_argument(
            "--fewer-cells",
            action="store_true", default=cls.default("fewer_cells"),
            help="Keep fewer octree cells around the points at the finest "
            "depth: less time and memory on large dense point clouds, a "
            "little less accurate on sparse ones",
        )
        parser.add_argument(
            "--plot", "-p",
            type=int, default=0,
            help="Number of iterations to plot (default: %(default)s)",
        )

    @classmethod
    def load(cls, args: argparse.Namespace) -> o3d.geometry.PointCloud:
        """Read the input point cloud, and create the output directory.

        Without the points which are not finite. Exit if one of them fails.

        """
        points = o3d.io.read_point_cloud(
            args.input, remove_nan_points=True, remove_infinite_points=True)
        if not points.has_points():
            sys.exit(
                f"repsr: error: no points could be read from {args.input}")
        try:
            Path(args.output).mkdir(parents=True, exist_ok=True)
        except OSError as error:
            sys.exit(f"repsr: error: no output directory: {error}")
        return points

    @classmethod
    def mesh(
        cls, vertices: np.ndarray, triangles: np.ndarray,
    ) -> o3d.geometry.TriangleMesh:
        """Return the Open3D mesh of the vertices and triangles."""
        return o3d.geometry.TriangleMesh(
            o3d.utility.Vector3dVector(vertices),
            # Open3D stores int32; int64 is over 100 times slower to convert
            o3d.utility.Vector3iVector(triangles.astype(np.int32)),
        )

    @classmethod
    def save(
        cls,
        args: argparse.Namespace,
        points: o3d.geometry.PointCloud,
        meshes: list[o3d.geometry.TriangleMesh],
        normals: list[np.ndarray] | None = None,
    ) -> None:
        """Save the last mesh and normals in the output directory.

        With ``--save-iters``, also the mesh and the normals of every
        iteration. The normals are saved on a copy of the points. Exit if
        there is no surface, or if they cannot be saved.

        """
        if not meshes[-1].has_triangles():
            sys.exit("repsr: error: no surface was found, nothing is saved")
        folder = Path(args.output)
        cloud = o3d.geometry.PointCloud(points.points)

        def write(suffix: str, index: int) -> None:
            # binary: ASCII files only keep 6 significant digits. Open3D
            # refuses the empty mesh of an iteration without surface
            done = o3d.io.write_triangle_mesh(
                folder / f"mesh{suffix}.ply",
                meshes[index], write_ascii=False, write_vertex_normals=False,
                write_vertex_colors=False, write_triangle_uvs=False,
            ) or not meshes[index].has_triangles()
            if normals is not None:
                cloud.normals = o3d.utility.Vector3dVector(normals[index])
                done &= o3d.io.write_point_cloud(
                    folder / f"normals{suffix}.ply",
                    cloud, write_ascii=False,
                )
            if not done:
                sys.exit(f"repsr: error: could not write in {args.output}")

        write("", -1)
        if getattr(args, "save_iters", False):
            for i in range(len(meshes)):
                write(f"_{i}", i)

    @classmethod
    def plot(
        cls,
        args: argparse.Namespace,
        points: o3d.geometry.PointCloud,
        meshes: list[o3d.geometry.TriangleMesh],
        normals: list[np.ndarray] | None = None,
        color: str = "coolwarm",
    ) -> None:
        """Plot ``--plot`` of the meshes, then of the normals (if any)."""
        if args.plot <= 0:
            return
        # here and not at the top: vedo (and VTK) is only needed to plot
        from vedo import Arrows, Mesh, Plotter, Points  # noqa: PLC0415

        # from the last one: --plot 1 shows the result
        selected = np.unique(
            np.linspace(len(meshes) - 1, 0, args.plot, dtype=int),
        )
        titles = [f"Iteration {i + 1}" for i in selected]
        positions = np.asarray(points.points)

        plotter = Plotter(
            N=len(selected), title="Iterative Poisson Surface Reconstruction",
        )
        for at, (i, title) in enumerate(zip(selected, titles, strict=True)):
            vertices = np.asarray(meshes[i].vertices)
            plotter.at(at).show(
                Mesh([vertices, np.asarray(meshes[i].triangles)]).clone(
                    deep=False).cmap(color, vertices[:, 0], n_colors=256),
                title,
            )
        plotter.interactive().close()

        if normals is None:
            return
        scale = np.linalg.norm(positions.max(0) - positions.min(0)) * 0.01
        plotter = Plotter(N=len(selected), title="Estimated Normals")
        for at, (i, title) in enumerate(zip(selected, titles, strict=True)):
            cloud = Points(positions, r=10).clone(deep=False).cmap(
                color, positions[:, 0], n_colors=256,
            )
            arrows = Arrows(
                positions, positions + normals[i] * scale, s=0.5,
            ).c("black")
            plotter.at(at).show(cloud, arrows, title)
        plotter.interactive().close()
