# Copyright (c) 2024-2026 Amin Darabi
# SPDX-License-Identifier: BSD-2-Clause
#
# This project started as a course project (IFT6113, Université de Montréal,
# Fall 2024) and has been developed further since then.

import argparse
import sys
from abc import ABC, abstractmethod


# Maybe it happens because unique journey from C++/Java to Python :D
class CLI(ABC):
    """Base class for all command line interfaces."""

    @classmethod
    def parser_handler(cls, parser: argparse.ArgumentParser) -> None:
        """Store the dispatching class and add --version.

        Every subclass must call super().parser_handler(parser) first.

        """
        # here and not at the top: this module is imported while the package
        # (which holds the version) is still being imported
        from . import __version__  # noqa: PLC0415

        parser.set_defaults(cls=cls)
        parser.description = cls.__doc__

        parser.add_argument(
            "--version",
            action="version",
            version=f"{__version__}",
        )

    @classmethod
    @abstractmethod
    def main(cls, args: argparse.Namespace) -> int:
        """Execute the command. Return an exit code."""
        # abstractmethod only stops a class from being instantiated, and
        # these classes never are: without this, a command without a main
        # would run nothing and exit with 0
        error_message = f"{cls.__name__} does not implement main"
        raise NotImplementedError(error_message)

    @classmethod
    def start(cls) -> None:
        """Universal entry point — never overridden."""
        parser = argparse.ArgumentParser()
        cls.parser_handler(parser)
        args = parser.parse_args()
        sys.exit(args.cls.main(args))
