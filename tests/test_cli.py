# Copyright (c) 2024-2026 Amin Darabi
# SPDX-License-Identifier: BSD-2-Clause
#
# This project started as a course project (IFT6113, Université de Montréal,
# Fall 2024) and has been developed further since then.
"""Tests of the command line interface: the parsers and the mains.

Run with ``pytest``, after ``pip install -e ".[test]"``.
"""

# the tests of pytest are plain assert statements
# ruff: noqa: S101

import argparse
import sys
from pathlib import Path
from typing import Literal
from unittest import mock

import numpy as np
import open3d as o3d
import pytest

import repsr
from repsr.__main__ import RePSR
from repsr._cli import CLI
from repsr.fused import Fused
from repsr.ipsr import IPSR
from repsr.psr import PSR
from repsr.utility import signed_volume

Command = Literal["psr", "ipsr", "fused"]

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

USAGE_ERROR = 2   # the exit code of argparse
NEARLY_ALL = 0.99   # of the normals are on the correct side

every_command = pytest.mark.parametrize("name", DEFAULTS)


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


def save(
    path: Path, points: np.ndarray, normals: np.ndarray | None = None,
) -> str:
    """Save a point cloud; returns its path, as an argument of a command."""
    cloud = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(points))
    if normals is not None:
        cloud.normals = o3d.utility.Vector3dVector(normals)
    o3d.io.write_point_cloud(path, cloud)
    return str(path)


def files(folder: Path) -> list[str]:
    """Names of the files in a folder, sorted."""
    return sorted(path.name for path in folder.iterdir())


def read(out: Path, name: str = "normals.ply") -> np.ndarray:
    """Read the normals of a saved file."""
    return np.asarray(o3d.io.read_point_cloud(out / name).normals)


def run_main(command: Command, out: Path, *options: str) -> int:
    """Run a command, which saves in ``out``; returns its exit code."""
    args = parser_of(RePSR).parse_args([command, *options, "-o", str(out)])
    return args.cls.main(args)


@pytest.fixture
def truth() -> np.ndarray:
    """Outward normals of the points of a small torus."""
    return torus(1500)[1]


@pytest.fixture
def unoriented(tmp_path: Path) -> str:
    """Path of these points, saved without their normals."""
    return save(tmp_path / "unoriented.ply", torus(1500)[0])


@pytest.fixture
def oriented(tmp_path: Path) -> str:
    """Path of these points, saved with their normals."""
    return save(tmp_path / "oriented.ply", *torus(1500))


@pytest.fixture
def out(tmp_path: Path) -> Path:
    """Output folder of a command, which has to create it."""
    return tmp_path / "out"


class TestParser:
    """The parsers of the commands."""

    @every_command
    def test_defaults(self, name: Command) -> None:
        """The defaults of the commands, which their users see."""
        command, expected = DEFAULTS[name]
        args = vars(parser_of(command).parse_args(["cloud.ply"]))
        assert args.pop("cls") is command
        assert args.pop("input") == "cloud.ply"
        assert args == expected

    @every_command
    def test_defaults_are_those_of_the_functions(self, name: Command) -> None:
        """The defaults come from the functions, which get the options."""
        command, expected = DEFAULTS[name]
        keywords = command.keywords(
            parser_of(command).parse_args(["cloud.ply"]))
        assert keywords == {key: command.default(key) for key in keywords}
        # every option which is not about files reaches the function
        assert set(expected) - set(keywords) == (
            {"output", "plot", "save_iters"} & set(expected))

    def test_help_shows_the_defaults(self) -> None:
        """The help shows the defaults of the options."""
        text = " ".join(parser_of(Fused).format_help().split())
        for hint in ("(default: 0.175)", "(default: visibility)",
                     "(default: 10)",
                     "(default: 10.0)", "(default: 1.1)", "(default: out/)"):
            assert hint in text
        assert "(default: visibility)" in " ".join(
            parser_of(IPSR).format_help().split())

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
        assert Fused.keywords(args) == {
            "init_method": "random", "seed": 3, "max_iter": 5,
            "k_neighbors": 20, "threshold": 0.05, "depth": 8,
            "point_weight": 2.0, "final_point_weight": 0.5, "scale": 1.2,
            "weighted": True, "boundary": "neumann", "watertight": True,
            "stop_fraction": 0.05, "fewer_cells": True, "noise": 0.1,
            "keep_outliers": True}
        assert (args.output, args.save_iters, args.plot) == (
            "results", True, 4)

    @pytest.mark.parametrize(("command", "option"), [
        (IPSR, "--noise"), (PSR, "--max-iter"), (Fused, "--annealing")])
    def test_options_of_other_commands_are_rejected(
        self, command: type[CLI], option: str,
    ) -> None:
        """A command only takes its own options."""
        with pytest.raises(SystemExit):
            parser_of(command).parse_args(["cloud.ply", option, "1"])

    @every_command
    def test_commands(self, name: Command) -> None:
        """The first argument chooses the command."""
        args = parser_of(RePSR).parse_args([name, "cloud.ply"])
        assert args.cls is DEFAULTS[name][0]
        assert args.input == "cloud.ply"

    @pytest.mark.parametrize("command", [RePSR, Fused])
    def test_version(
        self, command: type[CLI], capsys: pytest.CaptureFixture[str],
    ) -> None:
        """The program and its commands show the version of the package."""
        with pytest.raises(SystemExit) as stop:
            parser_of(command).parse_args(["--version"])
        assert stop.value.code == 0
        assert capsys.readouterr().out.strip() == repsr.__version__


class TestMain:
    """The mains of the commands, on a small torus."""

    def test_base_main_is_not_silent(self) -> None:
        """A command without a main is an error."""
        class Empty(CLI):
            pass
        with pytest.raises(NotImplementedError):
            Empty.main(argparse.Namespace())

    def test_without_command(self, capsys: pytest.CaptureFixture[str]) -> None:
        """The command is required: argparse stops with a usage error."""
        with pytest.raises(SystemExit) as stop:
            parser_of(RePSR).parse_args([])
        assert stop.value.code == USAGE_ERROR
        assert "command" in capsys.readouterr().err

    def test_fused(
        self, unoriented: str, truth: np.ndarray, out: Path,
    ) -> None:
        """The files of ``fused``, and those of its iterations."""
        assert run_main("fused", out, unoriented, "--seed", "0", "-s") == 0
        saved = files(out)
        meshes = [f for f in saved if f.startswith("mesh_")]
        assert "mesh.ply" in saved
        assert len(meshes) > 1
        assert len(meshes) == len(
            [f for f in saved if f.startswith("normals_")])
        normals = read(out)
        assert (np.einsum("ij,ij->i", normals, truth) > 0).mean() > NEARLY_ALL
        # the last saved iteration is the final result
        np.testing.assert_allclose(
            read(out, f"normals_{len(meshes) - 1}.ply"), normals)
        assert o3d.io.read_triangle_mesh(out / "mesh.ply").has_triangles()

    def test_ipsr(
        self, unoriented: str, truth: np.ndarray, out: Path,
    ) -> None:
        """The files of ``ipsr``: a mesh and normals which point outward."""
        assert run_main("ipsr", out, unoriented, "-i", "8") == 0
        assert files(out) == ["mesh.ply", "normals.ply"]
        assert (np.einsum(
            "ij,ij->i", read(out), truth) > 0).mean() > NEARLY_ALL

    def test_psr(self, oriented: str, out: Path) -> None:
        """The only file of ``psr``: a mesh."""
        assert run_main("psr", out, oriented, "--depth", "6") == 0
        assert files(out) == ["mesh.ply"]
        assert o3d.io.read_triangle_mesh(out / "mesh.ply").has_triangles()

    def test_saved_files_are_exact(self, tmp_path: Path, out: Path) -> None:
        """Coordinates like the ones of a map keep all their digits.

        The 6 digits of an ASCII file would flatten the torus.
        """
        cloud = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(
            torus(1500)[0] + [5e5, 4.5e6, 100]))
        path = save(tmp_path / "far.ply", cloud.points)
        assert run_main("fused", out, path, "--depth", "6", "-i", "2") == 0
        meshes, normals = Fused.function(cloud, depth=6, max_iter=2)
        mesh = o3d.io.read_triangle_mesh(out / "mesh.ply")
        np.testing.assert_array_equal(mesh.triangles, meshes[-1].triangles)
        np.testing.assert_allclose(
            mesh.vertices, meshes[-1].vertices, rtol=1e-12)
        saved = o3d.io.read_point_cloud(out / "normals.ply")
        np.testing.assert_array_equal(saved.points, cloud.points)
        np.testing.assert_allclose(saved.normals, normals[-1], atol=1e-9)

    @every_command
    def test_points_and_normals_which_are_not_finite(
        self, name: Command, tmp_path: Path, out: Path,
    ) -> None:
        """They are left out: the same volume as without them."""
        points, normals = torus(1500)
        points[::100], points[50::100], normals[::70] = np.nan, np.inf, np.nan
        path = save(tmp_path / "nan.ply", points, normals)
        assert run_main(name, out, path, "--depth", "6") == 0
        mesh = o3d.io.read_triangle_mesh(out / "mesh.ply")
        volume = signed_volume(mesh.vertices, mesh.triangles)
        assert volume / 3.158 == pytest.approx(1, abs=0.03)
        if name != "psr":
            assert len(read(out)) == 1500 - 30

    def test_no_surface_or_no_place_to_save_it(
        self, oriented: str, out: Path,
    ) -> None:
        """The program says why nothing is saved, and does not exit with 0."""
        with (
            mock.patch.object(
                PSR, "mesh", return_value=o3d.geometry.TriangleMesh()),
            pytest.raises(SystemExit, match="no surface"),
        ):
            run_main("psr", out, oriented)
        # a file instead of the output directory
        with pytest.raises(SystemExit, match="no output directory"):
            run_main("psr", Path(oriented), oriented)

    @pytest.mark.parametrize("name", ["mesh_0", "normals_0"])
    def test_no_place_to_save_an_iteration(
        self, name: str, unoriented: str, out: Path,
    ) -> None:
        """A directory instead of a file of an iteration."""
        (out / f"{name}.ply").mkdir(parents=True)
        with pytest.raises(SystemExit, match="could not write"):
            run_main("fused", out, unoriented, "--depth", "5", "-i", "1", "-s")

    def test_an_iteration_without_surface(
        self, unoriented: str, truth: np.ndarray, out: Path,
    ) -> None:
        """Open3D refuses to write an empty mesh: only the last one matters."""
        ball = o3d.geometry.TriangleMesh.create_sphere()
        with mock.patch.object(IPSR, "function", mock.create_autospec(
                IPSR.function, return_value=(
                    [o3d.geometry.TriangleMesh(), ball], [truth] * 2))):
            assert run_main("ipsr", out, unoriented, "-s") == 0
        assert files(out) == [
            "mesh.ply", "mesh_1.ply", "normals.ply", "normals_0.ply",
            "normals_1.ply"]

    @pytest.mark.parametrize(("number", "expected"), [
        (1, [5]), (2, [1, 5]), (9, [1, 2, 3, 4, 5])])
    def test_plots_end_with_the_result(
        self, number: int, expected: list[int],
    ) -> None:
        """Whatever their number, the last plot shows the final mesh."""
        meshes = [o3d.geometry.TriangleMesh.create_box() for _ in range(5)]
        vedo = mock.MagicMock()   # it would open a window
        with mock.patch.dict(sys.modules, vedo=vedo):
            PSR.plot(argparse.Namespace(plot=number),
                     o3d.geometry.PointCloud(), meshes)
        show = vedo.Plotter.return_value.at.return_value.show
        assert [call.args[-1] for call in show.call_args_list] == [
            f"Iteration {i}" for i in expected]

    def test_psr_turns_inward_normals(
        self, oriented: str, tmp_path: Path, out: Path,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        """They would give a second surface along the reconstruction cube."""
        points, normals = torus(1500)
        inward = save(tmp_path / "inward.ply", points, -normals)
        volumes = []
        for path, options, turned in (
                (oriented, (), False), (inward, (), True),
                (inward, ("--boundary", "neumann"), False)):
            assert run_main("psr", out, path, "--depth", "6", *options) == 0
            assert ("turned around" in capsys.readouterr().err) == turned
            mesh = o3d.io.read_triangle_mesh(out / "mesh.ply")
            volumes.append(signed_volume(mesh.vertices, mesh.triangles))
        assert volumes[0] / 3.158 == pytest.approx(1, abs=0.03)
        assert volumes[1] == pytest.approx(volumes[0], abs=1e-9)
        assert volumes[2] < 0   # as asked: inside out

    def test_psr_needs_normals(
        self, unoriented: str, tmp_path: Path, out: Path,
    ) -> None:
        """Points without normals, or with null ones, are an error."""
        zero = save(
            tmp_path / "zero.ply", torus(1500)[0], np.zeros((1500, 3)))
        for path in (unoriented, zero):
            with pytest.raises(SystemExit, match="no normals"):
                run_main("psr", out, path)

    @every_command
    def test_missing_input(
        self, name: Command, tmp_path: Path, out: Path,
    ) -> None:
        """An input which does not exist is an error of every command."""
        with pytest.raises(SystemExit, match="no points"):
            run_main(name, out, str(tmp_path / "missing.ply"))
