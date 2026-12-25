# Copyright (c) 2024-2026 Amin Darabi
# SPDX-License-Identifier: BSD-2-Clause
#
# This project started as a course project (IFT6113, Université de Montréal,
# Fall 2024) and has been developed further since then.
"""Tests of the command line interface: the parsers and the mains.

Run with ``python -m unittest discover -s tests`` (or with pytest).
"""

import argparse
import contextlib
import io
import os
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np
import open3d as o3d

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


class ParserTest(unittest.TestCase):
    """The parsers of the commands."""

    def test_defaults(self):
        for name, (command, expected) in DEFAULTS.items():
            with self.subTest(command=name):
                args = vars(parser_of(command).parse_args(["cloud.ply"]))
                self.assertIs(args.pop("cls"), command)
                self.assertEqual(args.pop("input"), "cloud.ply")
                self.assertEqual(args, expected)

    def test_defaults_are_those_of_the_functions(self):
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

    def test_help_shows_the_defaults(self):
        text = parser_of(Fused).format_help()
        for hint in ("(default: 0.175)", "(default: visibility)",
                     "(default: 10)",
                     "(default: 10.0)", "(default: 1.1)", "(default: out/)"):
            self.assertIn(hint, " ".join(text.split()))
        self.assertIn("(default: visibility)",
                      " ".join(parser_of(IPSR).format_help().split()))

    def test_options(self):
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

    def test_options_of_other_commands_are_rejected(self):
        for command, option in ((IPSR, "--noise"), (PSR, "--max-iter"),
                                (Fused, "--annealing")):
            with self.subTest(command=command.__name__), \
                    contextlib.redirect_stderr(io.StringIO()), \
                    self.assertRaises(SystemExit):
                parser_of(command).parse_args(["cloud.ply", option, "1"])

    def test_commands(self):
        parser = parser_of(RePSR)
        for name, (command, _) in DEFAULTS.items():
            with self.subTest(command=name):
                args = parser.parse_args([name, "cloud.ply"])
                self.assertIs(args.cls, command)
                self.assertEqual(args.input, "cloud.ply")

    def test_version(self):
        import repsr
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
    def setUpClass(cls):
        cls.folder = tempfile.TemporaryDirectory()
        points, normals = torus(1500)
        cloud = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(points))
        cls.unoriented = os.path.join(cls.folder.name, "unoriented.ply")
        o3d.io.write_point_cloud(cls.unoriented, cloud)
        cloud.normals = o3d.utility.Vector3dVector(normals)
        cls.oriented = os.path.join(cls.folder.name, "oriented.ply")
        o3d.io.write_point_cloud(cls.oriented, cloud)
        cls.truth = normals

    @classmethod
    def tearDownClass(cls):
        cls.folder.cleanup()

    def run_main(self, command, name, *options):
        """Run a command; returns its exit code and its output folder."""
        out = os.path.join(self.folder.name, name)
        args = parser_of(RePSR).parse_args([command, *options, "-o", out])
        with contextlib.redirect_stderr(io.StringIO()):   # progress bar
            return args.cls.main(args), out

    def read(self, out, name="normals.ply"):
        return np.asarray(o3d.io.read_point_cloud(
            os.path.join(out, name)).normals)

    def test_base_main_is_not_silent(self):
        class Empty(CLI):
            pass
        with self.assertRaises(NotImplementedError):
            Empty.main(argparse.Namespace())

    def test_without_command(self):
        # the command is required: argparse stops with a usage error
        text = io.StringIO()
        with contextlib.redirect_stderr(text), \
                self.assertRaises(SystemExit) as stop:
            parser_of(RePSR).parse_args([])
        self.assertEqual(stop.exception.code, 2)
        self.assertIn("command", text.getvalue())

    def test_fused(self):
        code, out = self.run_main(
            "fused", "fused", self.unoriented, "--seed", "0", "-s")
        self.assertEqual(code, 0)
        files = sorted(os.listdir(out))
        meshes = [f for f in files if f.startswith("mesh_")]
        self.assertIn("mesh.ply", files)
        self.assertGreater(len(meshes), 1)
        self.assertEqual(
            len(meshes), len([f for f in files if f.startswith("normals_")]))
        normals = self.read(out)
        self.assertGreater(
            (np.einsum("ij,ij->i", normals, self.truth) > 0).mean(), 0.99)
        # the last saved iteration is the final result
        np.testing.assert_allclose(
            self.read(out, f"normals_{len(meshes) - 1}.ply"), normals)
        self.assertGreater(len(o3d.io.read_triangle_mesh(
            os.path.join(out, "mesh.ply")).triangles), 0)

    def test_ipsr(self):
        code, out = self.run_main("ipsr", "ipsr", self.unoriented, "-i", "8")
        self.assertEqual(code, 0)
        self.assertEqual(sorted(os.listdir(out)), ["mesh.ply", "normals.ply"])
        self.assertGreater((np.einsum(
            "ij,ij->i", self.read(out), self.truth) > 0).mean(), 0.99)

    def test_psr(self):
        code, out = self.run_main("psr", "psr", self.oriented, "--depth", "6")
        self.assertEqual(code, 0)
        self.assertEqual(os.listdir(out), ["mesh.ply"])
        self.assertGreater(len(o3d.io.read_triangle_mesh(
            os.path.join(out, "mesh.ply")).triangles), 0)

    def test_saved_files_are_exact(self):
        # coordinates like the ones of a map: the 6 digits of an ASCII file
        # would flatten the torus
        cloud = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(
            torus(1500)[0] + [5e5, 4.5e6, 100]))
        path = os.path.join(self.folder.name, "far.ply")
        o3d.io.write_point_cloud(path, cloud)
        _, out = self.run_main("fused", "far", path, "--depth", "6", "-i", "2")
        with contextlib.redirect_stderr(io.StringIO()):   # progress bar
            meshes, normals = Fused.function(cloud, depth=6, max_iter=2)
        mesh = o3d.io.read_triangle_mesh(os.path.join(out, "mesh.ply"))
        np.testing.assert_array_equal(mesh.triangles, meshes[-1].triangles)
        np.testing.assert_allclose(
            mesh.vertices, meshes[-1].vertices, rtol=1e-12)
        saved = o3d.io.read_point_cloud(os.path.join(out, "normals.ply"))
        np.testing.assert_array_equal(saved.points, cloud.points)
        np.testing.assert_allclose(saved.normals, normals[-1], atol=1e-9)

    def test_points_and_normals_which_are_not_finite(self):
        # they are left out: the same volume as without them
        cloud = o3d.io.read_point_cloud(self.oriented)
        points, normals = np.array(cloud.points), np.array(cloud.normals)
        points[::100], points[50::100], normals[::70] = np.nan, np.inf, np.nan
        cloud.points = o3d.utility.Vector3dVector(points)
        cloud.normals = o3d.utility.Vector3dVector(normals)
        path = os.path.join(self.folder.name, "nan.ply")
        o3d.io.write_point_cloud(path, cloud)
        for command in DEFAULTS:
            with self.subTest(command=command):
                code, out = self.run_main(
                    command, f"nan_{command}", path, "--depth", "6")
                self.assertEqual(code, 0)
                mesh = o3d.io.read_triangle_mesh(os.path.join(out, "mesh.ply"))
                self.assertAlmostEqual(signed_volume(
                    mesh.vertices, mesh.triangles) / 3.158, 1.0, delta=0.03)
                if command != "psr":
                    self.assertEqual(len(self.read(out)), 1500 - 30)

    def test_no_surface_or_no_place_to_save_it(self):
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
                os.makedirs(os.path.join(
                    self.folder.name, f"no_{name}", f"{name}.ply"))
                with self.assertRaises(SystemExit) as stop:
                    self.run_main("fused", f"no_{name}", self.unoriented,
                                  "--depth", "5", "-i", "1", "-s")
                self.assertIn("could not write", str(stop.exception.code))

    def test_an_iteration_without_surface(self):
        # Open3D refuses to write an empty mesh: only the last one matters
        ball = o3d.geometry.TriangleMesh.create_sphere()
        with mock.patch.object(IPSR, "function", mock.create_autospec(
                IPSR.function, return_value=(
                    [o3d.geometry.TriangleMesh(), ball], [self.truth] * 2))):
            code, out = self.run_main("ipsr", "no_surface", self.unoriented,
                                      "-s")
        self.assertEqual(code, 0)
        self.assertEqual(sorted(os.listdir(out)), [
            "mesh.ply", "mesh_1.ply", "normals.ply", "normals_0.ply",
            "normals_1.ply"])

    def test_plots_end_with_the_result(self):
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

    def test_psr_turns_inward_normals(self):
        # they would give a second surface along the reconstruction cube
        cloud = o3d.io.read_point_cloud(self.oriented)
        cloud.normals = o3d.utility.Vector3dVector(
            -np.asarray(cloud.normals))
        inward = os.path.join(self.folder.name, "inward.ply")
        o3d.io.write_point_cloud(inward, cloud)
        volumes = []
        for path, options, turned in (
                (self.oriented, (), False), (inward, (), True),
                (inward, ("--boundary", "neumann"), False)):
            text = io.StringIO()
            with self.subTest(path=path, options=options), \
                    contextlib.redirect_stderr(text):
                args = parser_of(RePSR).parse_args([
                    "psr", path, "--depth", "6", *options, "-o",
                    os.path.join(self.folder.name, "turned")])
                self.assertEqual(args.cls.main(args), 0)
                self.assertEqual("turned around" in text.getvalue(), turned)
                mesh = o3d.io.read_triangle_mesh(
                    os.path.join(args.output, "mesh.ply"))
                volumes.append(signed_volume(mesh.vertices, mesh.triangles))
        self.assertAlmostEqual(volumes[0] / 3.158, 1.0, delta=0.03)
        self.assertAlmostEqual(volumes[1], volumes[0], places=9)
        self.assertLess(volumes[2], 0)   # as asked: inside out

    def test_psr_needs_normals(self):
        cloud = o3d.io.read_point_cloud(self.unoriented)
        cloud.normals = o3d.utility.Vector3dVector(np.zeros((1500, 3)))
        zero = os.path.join(self.folder.name, "zero.ply")
        o3d.io.write_point_cloud(zero, cloud)
        for path in (self.unoriented, zero):
            with self.subTest(path=path):
                with self.assertRaises(SystemExit) as stop:
                    self.run_main("psr", "psr_unoriented", path)
                self.assertIn("no normals", str(stop.exception.code))

    def test_missing_input(self):
        for command in DEFAULTS:
            with self.subTest(command=command), \
                    self.assertRaises(SystemExit) as stop:
                self.run_main(command, "missing", os.path.join(
                    self.folder.name, "missing.ply"))
            self.assertIn("no points", str(stop.exception.code))


if __name__ == "__main__":
    unittest.main()
