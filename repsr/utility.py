# This file is developed by Amin Darabi as part of the project of
# the course "Geometric Modeling and shape analysis" (IFT6113) at the
# Université de Montréal (UdeM) in Fall 2024.
"""Utility functions for the project.

Functions:
----------
- initial_normal(points: o3d.geometry.PointCloud, method: str = "random", \
seed=None) -> np.ndarray:
    Estimates initial normals for an unoriented point cloud using various \
methods.
- calculate_triangle_centroids(mesh: o3d.geometry.TriangleMesh) -> np.ndarray:
    Calculates the centroid of each triangle in the mesh.
- calculate_surfaces_normals(mesh: o3d.geometry.TriangleMesh) -> np.ndarray:
    Calculates the normal of each surface in the mesh.
- signed_volume(vertices: np.ndarray, triangles: np.ndarray) -> float:
    Signed volume enclosed by a triangle mesh.

Dependencies:
-------------
- numpy
- scipy
- open3d

"""

from itertools import product

import numpy as np
import open3d as o3d
import scipy as sp


def initial_normal(
        points: o3d.geometry.PointCloud,
        method: str = "random",
        seed: int | np.random.Generator | None = None,
):
    """Initial normal estimation for unoriented point cloud.

    The point cloud is not modified, and its normals (if any) are not used.

    Parameters
    ----------
    points : o3d.geometry.PointCloud
        Unoriented point cloud
    method : str, optional
        Method to estimate normals, by default "random"
        [random, estimate, heuristic, visibility]

        - random: uniform on the sphere
        - estimate: unoriented normals of the local planes (Open3D)
        - heuristic: towards the nearest of a few random points of the
          bounding box (locally consistent, not an orientation)
        - visibility: as iPSR, the average direction towards the viewpoints
          (out of 26 around the points) which see the point, by hidden point
          removal [Katz et al. 2007]; a point seen from none takes the normal
          of the nearest point which is seen
    seed : int | np.random.Generator, optional
        Seed of the random and heuristic methods, by default None (not
        reproducible)

    Returns
    -------
    np.ndarray
        Normal vectors for each point in the point cloud

    """
    rng = np.random.default_rng(seed)
    positions = np.asarray(points.points)

    if method == "random":
        normals = rng.normal(size=(len(positions), 3))
        return normals / np.linalg.norm(normals, axis=1)[:, None]
    if method == "estimate":
        # a cloud without normals: Open3D aligns the estimated normals with
        # the existing ones, which would leak the orientation of the input
        cloud = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(positions))
        cloud.estimate_normals()
        return -np.asarray(cloud.normals)
    if method == "visibility":
        return _visibility_normal(positions)
    if method != "heuristic":
        raise ValueError(f"Unknown initialization method: {method}")

    star_points = rng.random((np.sqrt(len(positions)).astype(int), 3))
    star_points = star_points * (positions.max(0) - positions.min(0)) + \
        positions.min(0)
    kd_tree = sp.spatial.KDTree(star_points)
    normals = star_points[kd_tree.query(positions)[1]] - positions

    return normals / np.linalg.norm(normals, axis=1)[:, None]


def _visibility_normal(
        positions: np.ndarray,
        radius: float = 100.0,
):
    """Visibility based initial normals of iPSR.

    The points are scaled into a unit cube; the 26 viewpoints are the
    corners, the face centers and the edge midpoints of the concentric cube
    with edge length three. The normal of a point is the average direction
    towards the viewpoints from which it is visible (hidden point removal
    with the given radius of the spherical projection). A point which is
    visible from none takes the normal of the nearest point which is visible
    (``[1, 0, 0]`` if no point is): on noisy points most of them are hidden
    behind others, and one direction for all of them points inward on one
    side of the shape.
    """
    low, high = positions.min(0), positions.max(0)
    unit = (positions - (low + high) / 2) / max((high - low).max(), 1e-12)
    cloud = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(unit))
    normals = np.zeros_like(unit)
    for view in product([-1.5, 0.0, 1.5], repeat=3):
        if not any(view):
            continue
        view = np.array(view)
        visible = np.asarray(cloud.hidden_point_removal(view, radius)[1])
        rays = view - unit[visible]
        normals[visible] += rays / np.linalg.norm(rays, axis=1)[:, None]

    hidden = np.linalg.norm(normals, axis=1) < 1e-9
    if hidden.all():
        normals[:] = [1.0, 0.0, 0.0]
    elif hidden.any():
        seen = np.flatnonzero(~hidden)
        nearest = sp.spatial.KDTree(unit[seen]).query(
            unit[hidden], workers=-1,
        )[1]
        normals[hidden] = normals[seen[nearest]]

    return normals / np.linalg.norm(normals, axis=1)[:, None]


def calculate_triangle_centroids(
    mesh: o3d.geometry.TriangleMesh,
):
    """Calculate the centroid of each triangle in the mesh.

    Parameters
    ----------
    mesh : o3d.geometry.TriangleMesh
        Input triangle mesh

    Returns
    -------
    np.ndarray
        Centroids of each triangle in the mesh

    """
    vertices = np.asarray(mesh.vertices)
    triangles = np.asarray(mesh.triangles)

    return (
        vertices[triangles[:, 0]] +
        vertices[triangles[:, 1]] +
        vertices[triangles[:, 2]]
    ) / 3


def calculate_surfaces_normals(
    mesh: o3d.geometry.TriangleMesh,
):
    """Calculate the normal of each surface in the mesh.

    Parameters
    ----------
    mesh : o3d.geometry.TriangleMesh
        Input triangle mesh

    Returns
    -------
    np.ndarray
        Normal of each surface in the mesh

    """
    vertices = np.asarray(mesh.vertices)
    triangles = np.asarray(mesh.triangles)

    return np.cross(
        vertices[triangles[:, 1]] - vertices[triangles[:, 0]],
        vertices[triangles[:, 2]] - vertices[triangles[:, 0]],
    )


def signed_volume(
    vertices: np.ndarray,
    triangles: np.ndarray,
) -> float:
    """Signed volume enclosed by a triangle mesh.

    Parameters
    ----------
    vertices : np.ndarray
        ``(v, 3)`` vertex positions
    triangles : np.ndarray
        ``(f, 3)`` vertex indices of the triangles

    Returns
    -------
    float
        Volume of the mesh, positive when the triangles are oriented
        outward and negative when the mesh is inside out

    """
    vertices = np.asarray(vertices, dtype=np.float64)
    triangles = np.asarray(triangles)
    if len(triangles) == 0:
        return 0.0
    corners = (vertices - vertices.mean(0))[triangles]

    return float(np.einsum(
        "ij,ij->i", corners[:, 0], np.cross(corners[:, 1], corners[:, 2]),
    ).sum() / 6)
