# Copyright (c) 2024-2026 Amin Darabi
# SPDX-License-Identifier: BSD-2-Clause
#
# This project started as a course project (IFT6113, Université de Montréal,
# Fall 2024) and has been developed further since then.
"""Poisson surface reconstruction of point clouds, oriented or not.

.. include:: README.md
"""

from .fused import fused_iterative_reconstruction
from .ipsr import iterative_poisson_reconstruction
from .psr import poisson_reconstruction
from .utility import calculate_triangle_centroids, initial_normal

__version__ = "0.4.0"
__author__ = "Amin Darabi"

# in the order of the website
__all__ = [
    "__version__",
    "calculate_triangle_centroids",
    "fused_iterative_reconstruction",
    "initial_normal",
    "iterative_poisson_reconstruction",
    "poisson_reconstruction",
]
