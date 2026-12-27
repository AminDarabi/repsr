# Copyright (c) 2024-2026 Amin Darabi
# SPDX-License-Identifier: BSD-2-Clause
#
# This project started as a course project (IFT6113, Université de Montréal,
# Fall 2024) and has been developed further since then.
"""Tests of the command line interface: the parsers and the mains.

Run with ``python -m unittest discover -s tests`` (or with pytest).
"""

# written for unittest, which comes with Python: pytest is not needed
# ruff: noqa: PT009, PT027

import argparse
import contextlib
import io
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import open3d as o3d

import repsr
from repsr.__main__ import RePSR
from repsr._cli import CLI
from repsr.fused import Fused
from repsr.ipsr import IPSR
from repsr.psr import PSR
from repsr.utility import signed_volume

# The defaults of the commands. They are read from the signatures of the
# functions the commands run: changing a default there changes the command
# line, and must be changed here too.
COMMON = {
    "output": "out/", "plot": 0, "scale": 1.1, "boundary": "dirichlet",
    "fewer_cells": False,
}
ITERATIONS = {
    "depth": 10, "point_weight": 10.0, "final_point_weight": None,
    "seed": None, "max_iter": 30, "k_neighbors": 10, "threshold": 0.175,
    "stop_fraction": 0.001, "weighted": False, "save_iters": False,
    "init_method": "visibility",
}
DEFAULTS = {
    "psr": (PSR, {**COMMON, "depth": 8, "point_weight": 2.0}),
    "ipsr": (IPSR, {**COMMON, **ITERATIONS}),
    "fused": (Fused, {
        **COMMON, **ITERATIONS, "max_iter": 60, "stop_fraction": 0.01,
        "watertight": False, "noise": None, "keep_outliers": False}),
}


def parser_of(command: type[CLI]) -> argparse.ArgumentParser:
    """Parser of a command, as built by CLI.start."""
    parser = argparse.ArgumentParser()
    command.parser_handler(parser)
    return parser


def torus(n: int, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Points of a torus and their outward normals."""
    rng = np.random.default_rng(seed)
    u, v = 2 * np.pi * rng.random((2, n))
    normals = np.stack(
        [np.cos(v) * np.cos(u), np.cos(v) * np.sin(u), np.sin(v)], 1)
    centers = np.stack([np.cos(u), np.sin(u), np.zeros_like(u)], 1)
    return centers + 0.4 * normals, normals


def files(folder: Path) -> list[str]:
    """Names of the files in a folder, sorted."""
    return sorted(path.name for path in folder.iterdir())


class ParserTest(unittest.TestCase):
    """The parsers of the commands."""

    def test_defaults(self) -> None:
        """The defaults of the commands, which their users see."""
        for name, (command, expected) in DEFAULTS.items():
            with self.subTest(command=name):
                args = vars(parser_of(command).parse_args(["cloud.ply"]))
                self.assertIs(args.pop("cls"), command)
                self.assertEqual(args.pop("input"), "cloud.ply")
                self.assertEqual(args, expected)

    def test_defaults_are_those_of_the_functions(self) -> None:
        """The defaults come from the functions, which get the options."""
        for name, (command, expected) in DEFAULTS.items():
            with self.subTest(command=name):
                keywords = command.keywords(
                    parser_of(command).parse_args(["cloud.ply"]))
                self.assertEqual(keywords, {
                    key: command.default(key) for key in keywords})
                # every option which is not about files reaches the function
                self.assertEqual(
                    set(expected) - set(keywords),
                    {"output", "plot", "save_iters"} & set(expected))

    def test_help_shows_the_defaults(self) -> None:
        """The help shows the defaults of the options."""
        text = parser_of(Fused).format_help()
        for hint in ("(default: 0.175)", "(default: visibility)",
                     "(default: 10)",
                     "(default: 10.0)", "(default: 1.1)", "(default: out/)"):
            self.assertIn(hint, " ".join(text.split()))
        self.assertIn("(default: visibility)",
                      " ".join(parser_of(IPSR).format_help().split()))

    def test_options(self) -> None:
        """All the options of ``fused`` reach its function."""
        args = parser_of(Fused).parse_args([
            "cloud.ply", "-o", "results", "--init", "random", "--seed",
            "3", "-i", "5", "-k", "20", "--threshold", "0.05", "--depth", "8",
            "-pw", "2", "-fpw", "0.5", "--scale", "1.2", "-w", "-s",
            "-p", "4",
            "--boundary", "neumann", "--watertight",
            "--stop-fraction", "0.05", "--fewer-cells", "--noise", "0.1",
            "--keep-outliers"])
        self.assertEqual(Fused.keywords(args), {
            "init_method": "random", "seed": 3, "max_iter": 5,
            "k_neighbors": 20, "threshold": 0.05, "depth": 8,
            "point_weight": 2.0, "final_point_weight": 0.5, "scale": 1.2,
            "weighted": True, "boundary": "neumann", "watertight": True,
            "stop_fraction": 0.05, "fewer_cells": True, "noise": 0.1,
            "keep_outliers": True})
        self.assertEqual((args.output, args.save_iters, args.plot),
                         ("results", True, 4))

    def test_options_of_other_commands_are_rejected(self) -> None:
        """A command only takes its own options."""
        for command, option in ((IPSR, "--noise"), (PSR, "--max-iter"),
                                (Fused, "--annealing")):
            with self.subTest(command=command.__name__), \
                    contextlib.redirect_stderr(io.StringIO()), \
                    self.assertRaises(SystemExit):
                parser_of(command).parse_args(["cloud.ply", option, "1"])

    def test_commands(self) -> None:
        """The first argument chooses the command."""
        parser = parser_of(RePSR)
        for name, (command, _) in DEFAULTS.items():
            with self.subTest(command=name):
                args = parser.parse_args([name, "cloud.ply"])
                self.assertIs(args.cls, command)
                self.assertEqual(args.input, "cloud.ply")

    def test_version(self) -> None:
        """The program and its commands show the version of the package."""
        for command in (RePSR, Fused):
            out = io.StringIO()
            with contextlib.redirect_stdout(out), \
                    self.assertRaises(SystemExit) as stop:
                parser_of(command).parse_args(["--version"])
            self.assertEqual(stop.exception.code, 0)
            self.assertEqual(out.getvalue().strip(), repsr.__version__)


class MainTest(unittest.TestCase):
    """The mains of the commands, on a small torus."""

    @classmethod
    def setUpClass(cls) -> None:
        """Save the points of a torus, with and without their normals."""
        cls.temporary = tempfile.TemporaryDirectory()
        cls.folder = Path(cls.temporary.name)
        points, normals = torus(1500)
        cloud = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(points))
        cls.unoriented = str(cls.folder / "unoriented.ply")
        o3d.io.write_point_cloud(cls.unoriented, cloud)
        cloud.normals = o3d.utility.Vector3dVector(normals)
        cls.oriented = str(cls.folder / "oriented.ply")
        o3d.io.write_point_cloud(cls.oriented, cloud)
        cls.truth = normals

    @classmethod
    def tearDownClass(cls) -> None:
        """Remove the files."""
        cls.temporary.cleanup()

    def run_main(
        self, command: str, name: str, *options: str,
    ) -> tuple[int, Path]:
        """Run a command; returns its exit code and its output folder."""
        out = self.folder / name
        args = parser_of(RePSR).parse_args([command, *options, "-o", str(out)])
        with contextlib.redirect_stderr(io.StringIO()):   # progress bar
            return args.cls.main(args), out

    def read(self, out: Path, name: str = "normals.ply") -> np.ndarray:
        """Read the normals of a saved file."""
        return np.asarray(o3d.io.read_point_cloud(out / name).normals)

    def test_base_main_is_not_silent(self) -> None:
        """A command without a main is an error."""
        class Empty(CLI):
            pass
        with self.assertRaises(NotImplementedError):
            Empty.main(argparse.Namespace())

    def test_without_command(self) -> None:
        """The command is required: argparse stops with a usage error."""
        text = io.StringIO()
        with contextlib.redirect_stderr(text), \
                self.assertRaises(SystemExit) as stop:
            parser_of(RePSR).parse_args([])
        self.assertEqual(stop.exception.code, 2)
        self.assertIn("command", text.getvalue())

    def test_fused(self) -> None:
        """The files of ``fused``, and those of its iterations."""
        code, out = self.run_main(
            "fused", "fused", self.unoriented, "--seed", "0", "-s")
        self.assertEqual(code, 0)
        saved = files(out)
        meshes = [f for f in saved if f.startswith("mesh_")]
        self.assertIn("mesh.ply", saved)
        self.assertGreater(len(meshes), 1)
        self.assertEqual(
            len(meshes), len([f for f in saved if f.startswith("normals_")]))
        normals = self.read(out)
        self.assertGreater(
            (np.einsum("ij,ij->i", normals, self.truth) > 0).mean(), 0.99)
        # the last saved iteration is the final result
        np.testing.assert_allclose(
            self.read(out, f"normals_{len(meshes) - 1}.ply"), normals)
        self.assertGreater(len(o3d.io.read_triangle_mesh(
            out / "mesh.ply").triangles), 0)

    def test_ipsr(self) -> None:
        """The files of ``ipsr``: a mesh and normals which point outward."""
        code, out = self.run_main("ipsr", "ipsr", self.unoriented, "-i", "8")
        self.assertEqual(code, 0)
        self.assertEqual(files(out), ["mesh.ply", "normals.ply"])
        self.assertGreater((np.einsum(
            "ij,ij->i", self.read(out), self.truth) > 0).mean(), 0.99)

    def test_psr(self) -> None:
        """The only file of ``psr``: a mesh."""
        code, out = self.run_main("psr", "psr", self.oriented, "--depth", "6")
        self.assertEqual(code, 0)
        self.assertEqual(files(out), ["mesh.ply"])
        self.assertGreater(len(o3d.io.read_triangle_mesh(
            out / "mesh.ply").triangles), 0)

    def test_saved_files_are_exact(self) -> None:
        """Coordinates like the ones of a map keep all their digits.

        The 6 digits of an ASCII file would flatten the torus.
        """
        cloud = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(
            torus(1500)[0] + [5e5, 4.5e6, 100]))
        path = str(self.folder / "far.ply")
        o3d.io.write_point_cloud(path, cloud)
        _, out = self.run_main("fused", "far", path, "--depth", "6", "-i", "2")
        with contextlib.redirect_stderr(io.StringIO()):   # progress bar
            meshes, normals = Fused.function(cloud, depth=6, max_iter=2)
        mesh = o3d.io.read_triangle_mesh(out / "mesh.ply")
        np.testing.assert_array_equal(mesh.triangles, meshes[-1].triangles)
        np.testing.assert_allclose(
            mesh.vertices, meshes[-1].vertices, rtol=1e-12)
        saved = o3d.io.read_point_cloud(out / "normals.ply")
        np.testing.assert_array_equal(saved.points, cloud.points)
        np.testing.assert_allclose(saved.normals, normals[-1], atol=1e-9)

    def test_points_and_normals_which_are_not_finite(self) -> None:
        """They are left out: the same volume as without them."""
        cloud = o3d.io.read_point_cloud(self.oriented)
        points, normals = np.array(cloud.points), np.array(cloud.normals)
        points[::100], points[50::100], normals[::70] = np.nan, np.inf, np.nan
        cloud.points = o3d.utility.Vector3dVector(points)
        cloud.normals = o3d.utility.Vector3dVector(normals)
        path = str(self.folder / "nan.ply")
        o3d.io.write_point_cloud(path, cloud)
        for command in DEFAULTS:
            with self.subTest(command=command):
                code, out = self.run_main(
                    command, f"nan_{command}", path, "--depth", "6")
                self.assertEqual(code, 0)
                mesh = o3d.io.read_triangle_mesh(out / "mesh.ply")
                self.assertAlmostEqual(signed_volume(
                    mesh.vertices, mesh.triangles) / 3.158, 1.0, delta=0.03)
                if command != "psr":
                    self.assertEqual(len(self.read(out)), 1500 - 30)

    def test_no_surface_or_no_place_to_save_it(self) -> None:
        """The program says why nothing is saved, and does not exit with 0."""
        with mock.patch.object(PSR, "mesh",
                               return_value=o3d.geometry.TriangleMesh()), \
                self.assertRaises(SystemExit) as stop:
            self.run_main("psr", "empty", self.oriented)
        self.assertIn("no surface", str(stop.exception.code))
        # a file instead of the output directory
        with self.assertRaises(SystemExit) as stop:
            self.run_main("psr", "oriented.ply", self.oriented)
        self.assertIn("no output directory", str(stop.exception.code))
        # a directory instead of a file of an iteration
        for name in ("mesh_0", "normals_0"):
            with self.subTest(name=name):
                (self.folder / f"no_{name}" / f"{name}.ply").mkdir(
                    parents=True)
                with self.assertRaises(SystemExit) as stop:
                    self.run_main("fused", f"no_{name}", self.unoriented,
                                  "--depth", "5", "-i", "1", "-s")
                self.assertIn("could not write", str(stop.exception.code))

    def test_an_iteration_without_surface(self) -> None:
        """Open3D refuses to write an empty mesh: only the last one matters."""
        ball = o3d.geometry.TriangleMesh.create_sphere()
        with mock.patch.object(IPSR, "function", mock.create_autospec(
                IPSR.function, return_value=(
                    [o3d.geometry.TriangleMesh(), ball], [self.truth] * 2))):
            code, out = self.run_main("ipsr", "no_surface", self.unoriented,
                                      "-s")
        self.assertEqual(code, 0)
        self.assertEqual(files(out), [
            "mesh.ply", "mesh_1.ply", "normals.ply", "normals_0.ply",
            "normals_1.ply"])

    def test_plots_end_with_the_result(self) -> None:
        """Whatever their number, the last plot shows the final mesh."""
        meshes = [o3d.geometry.TriangleMesh.create_box() for _ in range(5)]
        for number, expected in ((1, [5]), (2, [1, 5]), (9, [1, 2, 3, 4, 5])):
            vedo = mock.MagicMock()   # it would open a window
            with self.subTest(number=number), \
                    mock.patch.dict(sys.modules, vedo=vedo):
                PSR.plot(argparse.Namespace(plot=number),
                         o3d.geometry.PointCloud(), meshes)
                show = vedo.Plotter.return_value.at.return_value.show
                self.assertEqual(
                    [call.args[-1] for call in show.call_args_list],
                    [f"Iteration {i}" for i in expected])

    def test_psr_turns_inward_normals(self) -> None:
        """They would give a second surface along the reconstruction cube."""
        cloud = o3d.io.read_point_cloud(self.oriented)
        cloud.normals = o3d.utility.Vector3dVector(
            -np.asarray(cloud.normals))
        inward = str(self.folder / "inward.ply")
        o3d.io.write_point_cloud(inward, cloud)
        volumes = []
        for path, options, turned in (
                (self.oriented, (), False), (inward, (), True),
                (inward, ("--boundary", "neumann"), False)):
            text = io.StringIO()
            with self.subTest(path=path, options=options), \
                    contextlib.redirect_stderr(text):
                out = self.folder / "turned"
                args = parser_of(RePSR).parse_args([
                    "psr", path, "--depth", "6", *options, "-o", str(out)])
                self.assertEqual(args.cls.main(args), 0)
                self.assertEqual("turned around" in text.getvalue(), turned)
                mesh = o3d.io.read_triangle_mesh(out / "mesh.ply")
                volumes.append(signed_volume(mesh.vertices, mesh.triangles))
        self.assertAlmostEqual(volumes[0] / 3.158, 1.0, delta=0.03)
        self.assertAlmostEqual(volumes[1], volumes[0], places=9)
        self.assertLess(volumes[2], 0)   # as asked: inside out

    def test_psr_needs_normals(self) -> None:
        """Points without normals, or with null ones, are an error."""
        cloud = o3d.io.read_point_cloud(self.unoriented)
        cloud.normals = o3d.utility.Vector3dVector(np.zeros((1500, 3)))
        zero = str(self.folder / "zero.ply")
        o3d.io.write_point_cloud(zero, cloud)
        for path in (self.unoriented, zero):
            with self.subTest(path=path):
                with self.assertRaises(SystemExit) as stop:
                    self.run_main("psr", "psr_unoriented", path)
                self.assertIn("no normals", str(stop.exception.code))

    def test_missing_input(self) -> None:
        """An input which does not exist is an error of every command."""
        for command in DEFAULTS:
            with self.subTest(command=command), \
                    self.assertRaises(SystemExit) as stop:
                self.run_main(
                    command, "missing", str(self.folder / "missing.ply"))
            self.assertIn("no points", str(stop.exception.code))


if __name__ == "__main__":
    unittest.main()
