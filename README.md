![Alt text](https://github.com/AminDarabi/re_ipsr/blob/main/Sample.png)

# What does this repository provide?
**This repository contains a simple, hackable Python re-implementation of Poisson surface reconstruction (PSR), of iterative PSR (iPSR), and a modified version of iPSR (`fused`).**

Three reconstructions, each in one file you can read and change:
- **PSR** (`repsr psr`, `repsr/psr.py`): screened Poisson surface reconstruction of points with normals. NumPy and SciPy only, with the same discretization as the official C++ code.
- **iPSR** (`repsr ipsr`, `repsr/ipsr.py`): iterative PSR for points without normals. It runs the PSR above in a loop and estimates the normals on the way.
- **Fused iPSR** (`repsr fused`, `repsr/fused.py`): a modified iPSR, with the loop inside the solver. Same quality, 2 to 3 times faster in our tests. See [What is `fused`?](#what-is-fused)

There is nothing to compile: if you have Python and pip, you are ready to go.


One extension is also implemented in this program:
- Weighted normal updating which updates the normals at each iteration as
$$n_i = \sum_{j \in m} \frac{a_jn_j}{dist(p_i, f_j)}$$ for associated
faces $$f_j$$ and normals $$n_j$$, and distance dist($$p_i$$, $$f_j$$) from point $$p_i$$ to face
$$f_j$$

## Features
- Iterative normal estimation
- Multiple initialization methods for normals (including the visibility based one of iPSR)
- Weighted normal updating
- Meshes without cracks between octree cells of different sizes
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
- `--init`: Method to estimate initial normals (default: `visibility`; `ipsr` often does not converge from random normals, `fused` does but orients fewer normals correctly on noisy points)
  - `random`: uniform on the sphere
  - `estimate`: unoriented normals of the local planes (the normals of the input file, if any, are ignored)
  - `heuristic`: towards the nearest of a few random points of the bounding box (locally consistent, not an orientation)
  - `visibility`: the one of iPSR, the average direction towards the viewpoints (out of 26 around the points) which see the point, by hidden point removal; a point seen from none takes the normal of the nearest point which is seen
- `--seed`: Seed of the `random` and `heuristic` initial normals (default: not reproducible). The `visibility` and `estimate` ones do not depend on it
- `-i, --max-iter`: Maximum number of iterations (default: 30; for `fused`, of the finest stage)
- `-k, --k-neighbors`: Number of neighbors to consider (default: 10)
- `--threshold`: Convergence threshold on the mean of the 0.1% largest normal changes (default: 0.175, as iPSR)
- `-fpw, --final-point-weight`: Screening weight of the final mesh only (default: the point weight). For noisy points, a lower one than during the iterations (e.g. `-fpw 2`) gives a smoother and more accurate surface from the same normals, as in section 6.2 of the iPSR paper; on clean points it loses detail
- `-s, --save-iters`: Save intermediate iteration meshes and normals
- `-w, --weighted`: Use weighted normal updating

#### Choosing `k`
The best `-k` depends on the noise. In our tests, on 15 clean and 5 noisy scans:
- **Clean points**: a smaller `k` keeps more detail. `fused` gains about 0.5 points of IoU with `-k 5`, and loses about 1 with `-k 20`.
- **Noisy points**: a larger `k` with the weighted update (`-k 20 -w`) orients the normals slightly better and converges sooner. More than 30 iterations did not help.

The default of 10 is a compromise between the two.

#### Noisy points
For noisy points, we recommend:
```bash
repsr fused noisy_scan.ply -k 20 -w -fpw 2
```
What each part does, on our 5 noisy scans:
- `-fpw 2`: a smoother final mesh, about 1.7 points of IoU more. This is the one that matters most.
- `-k 20 -w`: converges sooner, in about half the time.

Keep the defaults for clean points: `-k 20` and `-fpw 2` lose detail there.

### Options of `fused`
- `--start-depth`: Depth of the first stage (default: two depths above the finest one)
- `--coarse-iters`: Maximum number of iterations of the stages before the finest one (default: 5)
- `--watertight`: Reconstruct the final mesh with Open3D (the official PoissonRecon) from the final normals. Without it, the meshes of `fused` are closed too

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
gradient solve, SciPy KD-tree for the sample density, surface extraction
without cracks), to be checked against the official implementation:
```python
from repsr import poisson_reconstruction
vertices, triangles, densities = poisson_reconstruction(points, normals, depth=8, point_weight=10)
```

## What is `fused`?
iPSR repeats two steps: reconstruct the surface from the current normals with
PSR, then update the normals from that surface. The original runs PSR as a
black box, so every iteration rebuilds the octree, the density estimate and
the linear systems, although only the normals change.

`fused` is the same loop with three changes:
1. **Build once.** Everything that depends only on the point positions is
   built one time: samples, density, octree, the matrices of the linear
   systems, and the matrices that give the right-hand side from the normals.
   An iteration applies these matrices to the normals, solves starting from
   the previous solution, extracts the surface and updates the normals.
2. **Coarse to fine.** The iterations start two octree depths above the
   finest one, on the samples gathered per cell of that depth. Every finer
   stage starts from the normals of the coarser one.
3. **Zero on the boundary.** As in the original iPSR, the indicator function
   is zero on the boundary of the domain (Dirichlet). This fixes which side
   is outside, so the loop also converges from random normals
   (`--init random`). `repsr ipsr` uses the Neumann boundary of
   `repsr/psr.py`: it needs the visibility based initial normals, and flips
   the result when it comes out inside out.

Both start from the visibility based normals of iPSR by default. `fused`
does not need them on clean points, but they orient more normals correctly
on noisy ones, and give the same result at every run.

The normal update and the stopping rule are those of iPSR: every face adds
its area-weighted normal to its k nearest samples, and the loop stops when
the average of the 0.1% largest normal changes is below 0.175.

```python
import open3d as o3d, repsr
meshes, normals = repsr.fused_iterative_reconstruction(o3d.io.read_point_cloud("bunny.ply"))
```

### How it compares
Both commands with their default options, on 20 scans of the reconstruction
benchmark of Berger et al. (5 shapes; sparse, dense, noisy and multi-view
stereo style scans; 1,200 to 29,000 points), on a laptop:

| Mean over the 20 scans | `repsr ipsr` | `repsr fused` |
|---|---|---|
| Volume overlap with the true shape (IoU) | 82.4% | 82.4% |
| Normals on the correct side | 98.3% | 98.3% |
| Time | 14 s | 5 s |
| Peak memory | 319 MB | 436 MB |

So `fused` gives the same result as iPSR, faster and with more memory. It
does not fix what iPSR cannot do:
- thin parts with few samples are reconstructed badly by both;
- on noisy points, both need a lower screening weight for the final mesh
  (`-fpw 2`: about 1.7 points of IoU more on the noisy scans).

### On larger and noisier clouds
The same comparison on the test set of PCPNet (Guerrero et al.): 19 shapes
of 100,000 points, clean and with three levels of noise, and 16 of them with
two uneven sampling densities. There are no true surfaces there, so the
score is the share of normals on the correct side. `ipsr` was run on the
clean and the medium noise clouds only:

| Normals on the correct side | Clouds | `repsr ipsr` | `repsr fused` |
|---|---|---|---|
| Clean | 19 | 98.8% | 98.8% |
| Low noise | 19 | not run | 98.9% |
| Uneven density, gradient | 16 | not run | 98.9% |
| Uneven density, stripes | 16 | not run | 98.6% |
| Medium noise | 19 | 94.2% | 94.4% |
| High noise | 19 | not run | 79.4% |

| Mean per cloud | `repsr ipsr` | `repsr fused` |
|---|---|---|
| Time, clean | 116 s | 49 s |
| Time, medium noise | 685 s | 215 s |
| Peak memory, clean | 2.2 GB | 3.3 GB |
| Peak memory, medium noise | 3.8 GB | 5.2 GB |

Both tables of this section were measured before two changes of December 2026:
the surface extraction without cracks, and a speed-up of both commands. Both
commands are faster now and use less memory. On the 9 clouds we measured
again, the normals were the same or slightly better.

- **Clean points, low noise and uneven density** are handled well. One shape
  (`column_head`) stays near 80% in every condition, with both commands;
  without it, `fused` is at 99.9% or more. That shape is made of overlapping
  parts: about a fifth of its points are on an inner surface buried under
  the ornaments, and their true normals point into the solid, which no
  reconstruction with one inside and one outside can reproduce.
- **Medium noise**: `fused` and `ipsr` give the same result. They are within
  0.5 points on 18 of the 19 clouds, and `fused` is ahead on the other. 14
  clouds reach 98% with `fused` and 13 with `ipsr`, and neither command
  converges within its 30 iterations.
- **High noise** is out of reach: no cloud reaches 98%, and nothing
  converges.
- **The initial normals matter on noisy points.** From random normals
  (`--init random`, mean of 3 seeds), `fused` gives the same result on the
  clean, low noise and uneven density clouds, but 91.3% on medium noise and
  67.8% on high noise, where the result of a single cloud changes by 12
  points between seeds on average.
- `-k 20 -w` (see [Noisy points](#noisy-points)) was tested from random
  normals only: about 1 point more normals on the correct side on medium and
  high noise. It does not recover the clouds that fail.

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
