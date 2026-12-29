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
import contextlib
import inspect
import io
import os
import re
import sys
from collections.abc import Callable
from pathlib import Path
from typing import get_args

import numpy as np
import open3d as o3d

from ._cli import CLI
from .utility import LARGEST, Boundary


def number(kind: type, low: float) -> Callable[[str], float]:
    """Type of an option: a finite number which is not below ``low``."""
    def read(text: str) -> float:
        value = kind(text)
        if not low <= value < float("inf"):
            error_message = f"not a number of at least {low}: {text}"
            raise argparse.ArgumentTypeError(error_message)
        return value
    read.__name__ = kind.__name__   # argparse says it when the text is none
    return read


def fraction(text: str) -> float:
    """Type of an option: a number above 0, at most 1."""
    value = float(text)
    if not 0 < value <= 1:
        error_message = f"not a number above 0, at most 1: {text}"
        raise argparse.ArgumentTypeError(error_message)
    return value


class _SolverCLI(CLI):
    """Base class of the reconstruction commands.

    A command runs ``function``: the defaults of its arguments are the
    defaults of the parameters of the function, shown by ``--help``. ``saved``
    are the names of the files of its result.

    """

    function = None
    saved = ("mesh.ply",)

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
            help="Path to the point cloud file (.ply, .pcd, .xyz, .xyzn, "
            ".xyzrgb or .pts)",
        )
        parser.add_argument(
            "--output", "-o",
            type=str, default="out/",
            help="Path to output directory (default: %(default)s)",
        )
        parser.add_argument(
            "--depth",
            type=number(int, 0), default=cls.default("depth"),
            help="Depth of the Poisson octree (default: %(default)s)",
        )
        parser.add_argument(
            "--point-weight", "-pw",
            type=number(float, 0), default=cls.default("point_weight"),
            help="Screening weight of the Poisson reconstruction "
            "(default: %(default)s)",
        )
        parser.add_argument(
            "--scale",
            type=number(float, 1), default=cls.default("scale"),
            help="Ratio between the reconstruction cube and the bounding box "
            "of the points, at least 1 (default: %(default)s)",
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
            "--plot", "-p",
            type=int, default=0,
            help="Number of iterations to plot (default: %(default)s)",
        )

    @classmethod
    def load(cls, args: argparse.Namespace) -> o3d.geometry.PointCloud:
        """Read the input point cloud, and create the output directory.

        Without the points which are not finite. Exit if one of them fails, or
        if the result would replace the input.

        """
        said = io.StringIO()   # Open3D prints its errors, it does not raise
        try:
            with contextlib.redirect_stdout(said):
                points = o3d.io.read_point_cloud(
                    args.input, remove_nan_points=True,
                    remove_infinite_points=True)
        # some letters in the path, on Windows
        except (RuntimeError, UnicodeDecodeError) as error:
            sys.exit(f"repsr: error: cannot open {args.input}: {error}")
        if sys.stderr:   # there is none without a console
            sys.stderr.write(said.getvalue())
        # of a damaged file it also returns the points which it did not read
        if not points.has_points() or "failed" in said.getvalue():
            sys.exit(
                f"repsr: error: no points could be read from {args.input}")
        if not 0 < np.ptp(points.points, axis=0).max() < LARGEST:
            sys.exit("repsr: error: all the points are at the same place, "
                     "or too far apart")
        try:
            Path(args.output).mkdir(parents=True, exist_ok=True)
        except OSError as error:
            sys.exit(f"repsr: error: no output directory: {error}")
        names, name = [*cls.saved], Path(args.input).name.lower()
        if getattr(args, "save_iters", False) and re.fullmatch(
                r"(mesh|normals)_\d+\.ply", name):
            names.append(name)   # the result of an iteration
        for file in (Path(args.output, name) for name in names):
            if file.exists() and file.samefile(args.input):
                sys.exit(f"repsr: error: the result would replace {file}, "
                         "choose another output directory")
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
        cloud = o3d.geometry.PointCloud(points.points)
        cloud.colors = points.colors

        def write(suffix: str, index: int) -> None:
            # binary: ASCII files only keep 6 significant digits. Open3D
            # refuses the empty mesh of an iteration without surface
            done = o3d.io.write_triangle_mesh(
                f"mesh{suffix}.ply",
                meshes[index], write_ascii=False, write_vertex_normals=False,
                write_vertex_colors=False, write_triangle_uvs=False,
            ) or not meshes[index].has_triangles()
            if normals is not None:
                cloud.normals = o3d.utility.Vector3dVector(normals[index])
                done &= o3d.io.write_point_cloud(
                    f"normals{suffix}.ply",
                    cloud, write_ascii=False,
                )
            if not done:
                sys.exit(f"repsr: error: could not write in {args.output}")

        # from inside the directory: on Windows, Open3D refuses a path with
        # letters which are not in the code page of the system
        here = Path.cwd()
        try:   # an empty one is the current directory
            os.chdir(Path(args.output))
        except OSError:   # it is gone, or it cannot be entered
            sys.exit(f"repsr: error: could not write in {args.output}")
        try:
            write("", -1)
            if getattr(args, "save_iters", False):
                for i in range(len(meshes)):
                    write(f"_{i}", i)
        finally:
            os.chdir(here)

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
        titles = [f"Iteration {i}" for i in selected]   # as the saved files
        positions = np.asarray(points.points)

        plotter = Plotter(
            N=len(selected), title="Poisson Surface Reconstruction",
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
