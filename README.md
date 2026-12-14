![Alt text](https://github.com/AminDarabi/re_ipsr/blob/main/Sample.png)

# Iterative Poisson Surface Reconstruction

This program is a python re-implementation of iterative Poisson Surface Reconstruction(iPSR) on unoriented point clouds. It iteratively estimates point normals and reconstructs the surface using the Poisson reconstruction algorithm. The program can visualize the reconstruction process and save intermediate results.

# What does this repository provide?
This repository provides an easy-to-use simple hackable [pure] python re-implementation (if you have python and pip, you are ready to go) for,
- Poisson surface reconstruction (PSR) with the same discretization as the official C++ code, but with NumPy and SciPy only, to be checked against the official implementation;
- Iterative Poisson surface reconstruction (iPSR) for unoriented point clouds
- An slightly improved fuesed version of iPSR


One extension is also implemented in this program:
- Weighted normal updating which updates the normals at each iteration as
$$n_i = \sum_{j \in m} \frac{a_jn_j}{dist(p_i, f_j)}$$ for associated
faces $$f_j$$ and normals $$n_j$$, and distance dist($$p_i$$, $$f_j$$) from point $$p_i$$ to face
$$f_j$$

## Features
- Iterative normal estimation
- Multiple initialization methods for normals (including the visibility based one of iPSR)
- Weighted normal updating
- Interactive visualization of reconstruction steps
- Support for saving intermediate results

## Requirements
- Python 3.10 or later (3.13 tested)
- NumPy
- SciPy
- Open3D 0.20 or later (files, point cloud and mesh types, and the final mesh of `--watertight`)
- Vedo
- tqdm

## Installation
From the root of the repository, install the package and its dependencies with pip:
```bash
pip install .
```
(use `pip install -e .` for an editable install while developing).

## Usage
Installing the package provides the `repsr` command, with one sub-command per
reconstruction:
```bash
repsr {fused,ipsr,psr} input_pointcloud.ply [options]
```
or, equivalently,
```bash
python -m repsr {fused,ipsr,psr} input_pointcloud.ply [options]
```
- `fused`: iPSR fused into the NumPy Poisson solver, coarse to fine, for unoriented points; see below. This is the one to use
- `ipsr`: iPSR around the pure NumPy / SciPy Poisson solver of `repsr/psr.py`, used as a black box, for unoriented points. The sign of the normals is free there (Neumann boundary): the final mesh and normals are flipped when the mesh comes out inside out
- `psr`: screened Poisson surface reconstruction of oriented points (the input file must have normals)

`repsr <command> --help` lists the options of a command with their defaults,
which are the defaults of the function the command runs.

### Options of all the commands
- `-o, --output`: Output directory (default: "out/")
- `--depth`: Depth of the Poisson octree (default: 10; 8 for `psr`). As the official solver, the NumPy one stops refining where the samples are sparse, but its time and memory grow ~4x per depth actually reached: depth 9 is practical
- `-pw, --point-weight`: Screening weight of the Poisson reconstruction (default: 10, as the original iPSR; 2 for `psr`)
- `--scale`: Ratio between the reconstruction cube and the bounding box of the points (default: 1.1)
- `-p, --plot`: Number of iterations to plot (default: 0)

### Options of `ipsr` and `fused`
- `--init`: Method to estimate initial normals (default: `random` for `fused`, `visibility` for `ipsr`, which often does not converge from random normals)
  - `random`: uniform on the sphere
  - `estimate`: unoriented normals of the local planes (the normals of the input file, if any, are ignored)
  - `heuristic`: towards the nearest of a few random points of the bounding box (locally consistent, not an orientation)
  - `visibility`: the one of iPSR, the average direction towards the viewpoints (out of 26 around the points) which see the point, by hidden point removal
- `--seed`: Seed of the initial normals (default: not reproducible)
- `-i, --max-iter`: Maximum number of iterations (default: 30; for `fused`, of the finest stage)
- `-k, --k-neighbors`: Number of neighbors to consider (default: 10)
- `--threshold`: Convergence threshold on the mean of the 0.1% largest normal changes (default: 0.175, as iPSR)
- `-fpw, --final-point-weight`: Screening weight of the final mesh only (default: the point weight). For noisy points, a lower one than during the iterations (e.g. `-fpw 2`) gives a smoother and more accurate surface from the same normals, as in section 6.2 of the iPSR paper; on clean points it loses detail
- `-s, --save-iters`: Save intermediate iteration meshes and normals
- `-w, --weighted`: Use weighted normal updating

### Options of `fused`
- `--start-depth`: Depth of the first stage (default: two depths above the finest one)
- `--coarse-iters`: Maximum number of iterations of the stages before the finest one (default: 5)
- `--watertight`: Reconstruct the final mesh with Open3D from the final normals: the meshes of the NumPy solver have cracks between the leaves of different octree depths

### Example
To reconstruct a point cloud with visualization and intermediate results:
```bash
repsr fused bunny.ply -i 20 -k 15 -p 5 -o results/ -s -w
```

### Pure Python Poisson reconstruction
`repsr/psr.py` re-implements screened Poisson surface reconstruction with
NumPy and SciPy only, following the discretisation of the official code
(adaptive octree with density-dependent depth, quadratic B-spline normal field,
hierarchical trilinear basis with depth-weighted screening, cascadic conjugate
gradient solve, SciPy KD-tree for the sample density, marching tetrahedra), to
be checked against the official implementation:
```python
from repsr import poisson_reconstruction
vertices, triangles, densities = poisson_reconstruction(points, normals, depth=8, point_weight=10)
```

### Fused iPSR (`repsr fused`)
The original iPSR runs screened PSR as a black box: every iteration rebuilds
the octree, the density estimate and the linear systems, although only the
normals change. `repsr/fused.py` runs the iPSR loop inside the NumPy solver:
- everything that depends only on the point positions (samples, density,
  octree, stiffness and screening matrices, interpolation between depths,
  KD-trees, and the matrices giving the right-hand side from the normals) is
  built once; an iteration applies these matrices to the normals, re-solves
  with conjugate gradients started from the previous solution, extracts the
  surface and updates the normals;
- the iterations go coarse to fine: they start a few depths above the
  finest one on the samples gathered per cell of that depth, and every
  finer stage inherits the normals of the coarser one;
- as in iPSR, the indicator function vanishes on the domain boundary
  (Dirichlet), which fixes the global sign of the normals and makes the
  iterations converge from random normals (with a Neumann boundary, as in
  `repsr ipsr` or Open3D, the result may come out inside out, and some runs
  do not converge);
- the normal update and stopping rule are those of iPSR (k nearest samples
  of every face, area-weighted; average of the 0.1% largest normal changes
  below 0.175).

```python
import open3d as o3d, repsr
meshes, normals = repsr.fused_iterative_reconstruction(o3d.io.read_point_cloud("bunny.ply"))
```

## Output
The program generates in the output directory:
- Final reconstructed mesh (`mesh.ply`)
- Final estimated normals (`normals.ply`)
- With `-s`, the mesh of every iteration (`mesh_i.ply`) and the normals it was reconstructed from (`normals_i.ply`)

## Tests
The tests reconstruct an analytic torus, whose surface and normals are
known, with every solver, and run the commands:
```bash
python -m unittest discover -s tests
```

## Acknowledgment
This program is developed Based on Iterative Poisson Surface Reconstruction by Fei Hou, Chiyu Wang, Wencheng Wang, Hong Qin, Chen Qian, Ying He in 2022 (https://lcs.ios.ac.cn/~houf/pages/ipsr/index.html).

The Poisson solver follows the original implementation of Poisson surface
reconstruction by Michael Kazhdan and et al. (http://www.cs.jhu.edu/~misha/Code/PoissonRecon/Version8.0/), which is also used, through Open3D, for the final mesh of `--watertight`.
