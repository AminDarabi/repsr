# This file is developed by Amin Darabi as part of the project of
# the course "Geometric Modeling and shape analysis" (IFT6113) at the
# Université de Montréal (UdeM) in Fall 2024.
"""Tests of the command line interface: the parsers and the mains.

Run with ``python -m unittest discover -s tests`` (or with pytest).
"""

import argparse
import contextlib
import io
import os
import tempfile
import unittest

import numpy as np
import open3d as o3d

from repsr.__main__ import RePSR
from repsr._cli import CLI
from repsr.fused import Fused
from repsr.ipsr import IPSR
from repsr.psr import PSR

# The defaults of the commands. They are read from the signatures of the
# functions the commands run: changing a default there changes the command
# line, and must be changed here too.
COMMON = {"output": "out/", "plot": 0}
ITERATIONS = {
    "depth": 10, "point_weight": 10.0, "final_point_weight": None,
    "scale": 1.1, "seed": None, "max_iter": 30, "k_neighbors": 10,
    "threshold": 0.175, "weighted": False, "save_iters": False,
}
DEFAULTS = {
    "psr": (PSR, {**COMMON, "depth": 8, "point_weight": 2.0, "scale": 1.1}),
    "ipsr": (IPSR, {**COMMON, **ITERATIONS, "init_method": "visibility"}),
    "fused": (Fused, {
        **COMMON, **ITERATIONS, "init_method": "visibility",
        "start_depth": None,
        "coarse_iters": 5, "watertight": False}),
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
            "--start-depth", "6", "--coarse-iters", "2", "--watertight"])
        self.assertEqual(Fused.keywords(args), {
            "init_method": "random", "seed": 3, "max_iter": 5,
            "k_neighbors": 20, "threshold": 0.05, "depth": 8,
            "point_weight": 2.0, "final_point_weight": 0.5, "scale": 1.2,
            "weighted": True, "start_depth": 6, "coarse_iters": 2,
            "watertight": True})
        self.assertEqual((args.output, args.save_iters, args.plot),
                         ("results", True, 4))

    def test_options_of_other_commands_are_rejected(self):
        for command, option in ((IPSR, "--coarse-iters"), (PSR, "--init"),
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

    def test_psr_needs_normals(self):
        with self.assertRaises(SystemExit) as stop:
            self.run_main("psr", "psr_unoriented", self.unoriented)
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
