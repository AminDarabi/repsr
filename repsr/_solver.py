# This file is developed by Amin Darabi as part of the project of
# the course "Geometric Modeling and shape analysis" (IFT6113) at the
# Université de Montréal (UdeM) in Fall 2024.
"""Base of the commands which reconstruct a surface from a point cloud.

The arguments common to all the reconstructions, and what they all do around
the reconstruction itself: read the point cloud, save and plot the results.

"""

import argparse
import inspect
import os
import sys

import numpy as np
import open3d as o3d

from ._cli import CLI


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
            "--plot", "-p",
            type=int, default=0,
            help="Number of iterations to plot (default: %(default)s)",
        )

    @classmethod
    def load(cls, args: argparse.Namespace) -> o3d.geometry.PointCloud:
        """Read the input point cloud (exit if there is none)."""
        points = o3d.io.read_point_cloud(args.input)
        if not points.has_points():
            sys.exit(f"repsr: error: no points could be read from {args.input}")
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
        iteration. The normals are saved on a copy of the points.

        """
        os.makedirs(args.output, exist_ok=True)
        cloud = o3d.geometry.PointCloud(points.points)

        def write(suffix: str, index: int) -> None:
            # binary: ASCII files only keep 6 significant digits
            o3d.io.write_triangle_mesh(
                os.path.join(args.output, f"mesh{suffix}.ply"),
                meshes[index], write_ascii=False, write_vertex_normals=False,
                write_vertex_colors=False, write_triangle_uvs=False,
            )
            if normals is not None:
                cloud.normals = o3d.utility.Vector3dVector(normals[index])
                o3d.io.write_point_cloud(
                    os.path.join(args.output, f"normals{suffix}.ply"),
                    cloud, write_ascii=False,
                )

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

        selected = np.unique(
            np.linspace(0, len(meshes) - 1, args.plot, dtype=int),
        )
        titles = [f"Iteration {i + 1}" for i in selected]
        positions = np.asarray(points.points)

        plotter = Plotter(
            N=len(selected), title="Iterative Poisson Surface Reconstruction",
        )
        for at, (i, title) in enumerate(zip(selected, titles)):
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
        for at, (i, title) in enumerate(zip(selected, titles)):
            cloud = Points(positions, r=10).clone(deep=False).cmap(
                color, positions[:, 0], n_colors=256,
            )
            arrows = Arrows(
                positions, positions + normals[i] * scale, s=0.5,
            ).c("black")
            plotter.at(at).show(cloud, arrows, title)
        plotter.interactive().close()
