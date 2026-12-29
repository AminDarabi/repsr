# Copyright (c) 2024-2026 Amin Darabi
# SPDX-License-Identifier: BSD-2-Clause
#
# This project started as a course project (IFT6113, Université de Montréal,
# Fall 2024) and has been developed further since then.
"""Command line interface for repsr.

Reconstruct the surface of a point cloud, save and plot the results.

Usage: ``repsr {fused,ipsr,psr} input.ply [options]`` or
``python -m repsr {fused,ipsr,psr} input.ply [options]``

"""

import argparse

from ._cli import CLI
from .fused import Fused
from .ipsr import IPSR
from .psr import PSR

_COMMANDS = [Fused, IPSR, PSR]


class RePSR(CLI):
    """Surface reconstruction of point clouds, oriented or not."""

    @classmethod
    def parser_handler(cls, parser: argparse.ArgumentParser) -> None:
        """Add one sub-command per reconstruction."""
        super().parser_handler(parser)
        parser.prog = "repsr"

        subparsers = parser.add_subparsers(
            title="commands", metavar="command", required=True)
        for command in _COMMANDS:
            command.parser_handler(
                subparsers.add_parser(
                    command.__name__.lower(),
                    help=(command.__doc__ or " ").splitlines()[0],
                ),
            )


if __name__ == "__main__":
    RePSR.start()
