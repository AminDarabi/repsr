# This file is developed by Amin Darabi as part of the project of
# the course "Geometric Modeling and shape analysis" (IFT6113) at the
# Université de Montréal (UdeM) in Fall 2024.
"""Poisson surface reconstruction of point clouds, oriented or not."""

from .fused import fused_iterative_reconstruction
from .ipsr import iterative_poisson_reconstruction
from .psr import poisson_reconstruction
from .utility import calculate_triangle_centroids, initial_normal

__version__ = "0.3.1"
__author__ = "Amin Darabi"

__all__ = [
    "__version__",
    "calculate_triangle_centroids",
    "fused_iterative_reconstruction",
    "initial_normal",
    "iterative_poisson_reconstruction",
    "poisson_reconstruction",
]
