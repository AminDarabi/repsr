![Alt text](https://github.com/AminDarabi/re_ipsr/blob/main/Sample.png)

# What does this repository provide?
**This repository contains a simple, hackable Python re-implementation of Poisson surface reconstruction (PSR), of iterative PSR (iPSR), and a modified version of iPSR (`fused`).**

Three reconstructions, each in one file you can read and change:
- **PSR** (`repsr psr`, `repsr/psr.py`): screened Poisson surface reconstruction of points with normals. NumPy and SciPy only, with the same discretization as the official C++ code.
- **iPSR** (`repsr ipsr`, `repsr/ipsr.py`): iterative PSR for points without normals. It runs the PSR above in a loop and estimates the normals on the way.
- **Fused iPSR** (`repsr fused`, `repsr/fused.py`): a modified iPSR, with the loop inside the solver. In our tests: same quality on clean points and about 3 times faster, better on noisy points and with outliers. See [What is `fused`?](#what-is-fused)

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
- Noisy points and outliers (`fused`): the octree is not finer than the noise, and points which are not on the surface are left out
- Interactive visualization of reconstruction steps
- Support for saving intermediate results

## Requirements
- Python 3.10 or later (3.13 and 3.14 tested)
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
- `fused`: iPSR fused into the NumPy Poisson solver, for unoriented points; see below. This is the one to use
- `ipsr`: iPSR around the pure NumPy / SciPy Poisson solver of `repsr/psr.py`, used as a black box, for unoriented points
- `psr`: screened Poisson surface reconstruction of oriented points (the input file must have normals). They should point outward: if they point inward, `psr` turns them around and says so

The input is a point cloud file which Open3D can read (`.ply`, `.pcd`, `.pts`, `.xyz` or `.xyzn`). Points with coordinates which are not numbers are left out.

`repsr <command> --help` lists the options of a command with their defaults,
which are the defaults of the function the command runs.

### Options of all the commands
- `-o, --output`: Output directory (default: "out/")
- `--depth`: Depth of the Poisson octree (default: 10; 8 for `psr`). As the official solver, the NumPy one stops refining where the samples are sparse, but its time and memory grow ~4x per depth actually reached: depth 9 is practical
- `-pw, --point-weight`: Screening weight of the Poisson reconstruction (default: 10, as the original iPSR; 2 for `psr`)
- `--scale`: Ratio between the reconstruction cube and the bounding box of the points (default: 1.1)
- `--boundary`: What happens on the border of the reconstruction cube (default: `dirichlet`)
  - `dirichlet`: the border is outside, as in the original iPSR. The mesh is always closed, and outliers do much less harm to `psr`
  - `neumann`: the border is free, as in Open3D. The mesh is open where it reaches the border: for [open surfaces](#open-surfaces) which span the whole cloud, like a terrain, or for a room seen from inside
- `--fewer-cells`: Keep fewer octree cells around the points at the finest depth. On a dense cloud of 100,000 points this saved about 20% of the time and 1 GB of memory. On sparse points `psr` gets a little less accurate (0.1 points of IoU on average on our scans, 0.4 at most)
- `-p, --plot`: Number of iterations to plot (default: 0)

### Options of `ipsr` and `fused`
- `--init`: Method to estimate initial normals (default: `visibility`). From random normals, both commands end at about the same result, in more iterations; with `--boundary neumann`, half of the normals can end on the wrong side
  - `random`: uniform on the sphere
  - `estimate`: unoriented normals of the local planes (the normals of the input file, if any, are ignored); the one to use for [open surfaces](#open-surfaces)
  - `heuristic`: towards the nearest of a few random points of the bounding box (locally consistent, not an orientation)
  - `visibility`: the one of iPSR, the average direction towards the viewpoints (out of 26 around the points) which see the point, by hidden point removal; a point seen from none takes the normal of the nearest point which is seen. On large clouds, `fused` computes them for 20,000 points only (or a tenth of the points, if that is more), and the others take the normal of the nearest one
- `--seed`: Seed of the `random` and `heuristic` initial normals (default: not reproducible). The `visibility` and `estimate` ones do not depend on it
- `-i, --max-iter`: Maximum number of iterations (default: 30, as iPSR; 60 for `fused`, which nearly always stops much earlier)
- `-k, --k-neighbors`: Number of neighbors to consider (default: 10)
- `--threshold`: The iterations stop when the mean of the largest normal changes is below it (default: 0.175, as iPSR)
- `--stop-fraction`: Which part of the normal changes, the largest ones, `--threshold` looks at (default: 0.001 for `ipsr`, as the original; 0.01 for `fused`). A larger one stops earlier. On our scans, 0.01 gives the same result as 0.001 in fewer iterations; 0.1 loses 0.6 points of IoU on average and 6 on the worst scan
- `-fpw, --final-point-weight`: Screening weight of the final mesh only (default: the point weight; at most 2 for `fused` when it finds noise). For noisy points, a lower one than during the iterations gives a smoother and more accurate surface from the same normals, as in section 6.2 of the iPSR paper; on clean points it loses detail
- `-s, --save-iters`: Save intermediate iteration meshes and normals
- `-w, --weighted`: Use weighted normal updating

#### Choosing `k`
The default of 10 is a compromise. In our tests with `fused`:
- **Clean points**: a smaller `k` keeps more detail, and a larger screening weight of the final mesh follows the points better. On our 15 clean scans, `-k 5 -fpw 40` gains 1.1 points of IoU on average, and `-k 20` loses 0.7. Do not use `-k 5 -fpw 40` on noisy points: on our 5 noisy scans it loses 3.6 points.
- **Noisy points**: a larger `k` with the weighted update (`-k 20 -w`) does not help on average. What matters is the depth (see below).

#### Noisy points
In octree cells smaller than the noise, the surface follows the noise and its normals are wrong. So `fused` estimates the noise of the points first. When it finds some:
- the cells of the iterations are at least 1.6 times as wide as the standard deviation of the noise;
- the final mesh is one octree depth finer, with a screening weight of at most 2.

The progress bar shows the depth and the noise. The estimate is one number for the whole cloud, and it can be wrong. Give the standard deviation yourself with `--noise` then:
- `--noise 0` switches the limit off, for example when points on a regular grid (the centers of voxels) or a very thin wall are taken for a noisy layer;
- half of the estimated value helps when parts of a thin shape are missing: walls which are only 3 to 4 times as thick as the noise can get lost in the large cells.

`ipsr` does not do this. For noisy points, give it a lower depth, as the authors of iPSR recommend:
```bash
repsr ipsr noisy_scan.ply --depth 7 -fpw 2
```

#### Outliers
`fused` leaves out the points which are not on the surface: those which are much farther from their neighbors than the other points, and are alone or fill a volume together with the ones around them. They get the normal of the nearest other point. The progress bar shows how many were left out. Outliers very close to the surface are not found, but they do little harm. A part which is sampled much more sparsely than the rest, and is noisy too, can be taken for outliers: if the progress bar shows outliers in a cloud which should have none, compare the result with that of `--keep-outliers`.

### Options of `fused`
- `--noise`: Standard deviation of the noise of the points, in their unit (default: estimated from the points; 0 for no limit on the depth)
- `--keep-outliers`: Use all the points
- `--watertight`: Reconstruct the final mesh with Open3D (the official PoissonRecon) from the final normals: about half the triangles, but the mesh can be open on the border of the cube and have edges with more than two triangles. Without it, the mesh is always closed, except with `--boundary neumann`

#### Open surfaces
By default every mesh is closed. This is right for an object, also when a part of it was not seen, but not for a surface which spans the whole cloud, like a terrain or a single wall: it becomes a closed slab with half of the normals on the wrong side. For these, use
```bash
repsr fused terrain.ply --boundary neumann --init estimate
```
`ipsr` has the same options. The default initial normals point towards where a point is seen from, and such a surface is seen from both sides, so they do not help there. Which side is "outside" is arbitrary for an open surface.

On 28 open shapes which we generated, most of them noisy, these options put 97% of the normals on one side, and the defaults 92%. They are not better on every shape: a noisy open tube fell from 99% to 70%. If a result looks wrong, compare it with the default.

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

`fused` is the same loop with these changes:
1. **Build once.** Everything that depends only on the point positions is
   built one time: samples, density, octree, the matrices of the linear
   systems, and the matrices that give the right-hand side from the normals.
   An iteration applies these matrices to the normals, solves starting from
   the previous solution, extracts the surface and updates the normals.
2. **Zero on the boundary.** As in the original iPSR, the indicator function
   is zero on the boundary of the domain (Dirichlet). This fixes which side
   is outside, so the loop also converges from random normals
   (`--init random`). `repsr ipsr` does the same.
3. **Noise and outliers.** The noise of the points limits the depth of the
   iterations, and the points which are not on the surface are left out (see
   [Noisy points](#noisy-points) and [Outliers](#outliers)).

Both start from the visibility based normals of iPSR by default. On closed
shapes `fused` does not need them: it ends at about the same result from
random normals. But they save iterations, and give the same result at every
run.

The normal update is that of iPSR: every face adds its area-weighted normal
to its k nearest samples. The loop stops when the average of the 0.1% largest
normal changes is below 0.175 in iPSR and `ipsr`, and that of the 1% largest
ones in `fused`: on noisy points a few normals keep changing for long, without
an effect on the surface.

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
| Volume overlap with the true shape (IoU) | 82.6% | 82.8% |
| Normals on the correct side | 98.4% | 98.3% |
| Time | 14 s | 1.5 s |
| Peak memory | 343 MB | 382 MB |

So `fused` gives the same result as iPSR on the 15 clean scans, and a better one
on average on the 5 noisy scans (IoU 83.8% against 82.4%), with a little more
memory. It is 2.5 to 6 times faster on the clean scans, and 13 to 22 times on
the noisy ones, where `ipsr` uses nearly all its 30 iterations, on cells
smaller than the noise.

Thin parts with few samples are reconstructed badly by both: more than half
of the lost volume is in one of the 5 shapes, `daratech`, whose walls are
thinner than two distances between its points. The median IoU is 91%.

The benchmark also has 10 scans with outliers. `fused` leaves them out and
reaches an IoU of 88%. `ipsr` uses all the points and reaches 21%.

### On larger and noisier clouds
The same comparison on the test set of PCPNet (Guerrero et al.): 19 shapes
of 100,000 points, clean and with three levels of noise, and 16 of them with
two uneven sampling densities. There are no true surfaces there, so the
score is the share of normals on the correct side. On medium and high noise,
`ipsr` was run with the depth that `fused` finds for each cloud (6 for nearly
all the ones with medium noise, 5 with high noise) and `-fpw 2`:

| Normals on the correct side | Clouds | `repsr ipsr` | `repsr fused` |
|---|---|---|---|
| Clean | 19 | 98.8% | 98.8% |
| Low noise | 19 | 98.9% | 99.0% |
| Uneven density, gradient | 16 | 98.9% | 98.9% |
| Uneven density, stripes | 16 | 98.7% | 98.7% |
| Medium noise | 19 | 96.1% | 96.8% |
| High noise | 19 | 90.8% | 94.5% |

| Mean per cloud | `repsr ipsr` | `repsr fused` |
|---|---|---|
| Time, clean | 56 s | 17 s |
| Time, medium noise | 10 s | 4.7 s |
| Time, high noise | 5.2 s | 3.4 s |
| Peak memory, clean | 2.1 GB | 3.0 GB |
| Peak memory, medium noise | 0.3 GB | 0.8 GB |

- **Clean points, low noise and uneven density** are handled well. One shape
  (`column_head`) stays at 77 to 83% in these conditions; without it, `fused`
  is at 99.2% or more on every cloud. That shape is made of overlapping parts:
  about a fifth of its points are on an inner surface buried under the
  ornaments, and their true normals point into the solid.
- **Noise**: the lower depth matters most, also for `ipsr`. With `fused`,
  14 of the 19 clouds with medium noise and 10 of those with high noise reach
  98%.
- **The initial normals** hardly matter for `fused`: from random normals the
  means are within 0.4 points on clean, medium and high noise clouds and on
  the 20 scans.

## Output
The program generates in the output directory:
- Final reconstructed mesh (`mesh.ply`)
- Final estimated normals (`normals.ply`)
- With `-s`, the mesh of every iteration (`mesh_i.ply`) and the normals it was reconstructed from (`normals_i.ply`)

## Tests
The tests reconstruct an analytic torus, whose surface and normals are
known, with every solver, also with noise and outliers, and run the commands:
```bash
python -m unittest discover -s tests
```

## Acknowledgment
This program is developed Based on Iterative Poisson Surface Reconstruction by Fei Hou, Chiyu Wang, Wencheng Wang, Hong Qin, Chen Qian, Ying He in 2022 (https://lcs.ios.ac.cn/~houf/pages/ipsr/index.html).

The Poisson solver follows the original implementation of Poisson surface
reconstruction by Michael Kazhdan and et al. (http://www.cs.jhu.edu/~misha/Code/PoissonRecon/Version8.0/), which is also used, through Open3D, for the final mesh of `--watertight`.
