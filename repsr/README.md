# Guide

repsr reconstructs surfaces from point clouds, with or without normals. The [website](https://amindarabi.github.io/repsr/) shows how to install and start it. This page has the options, the method and [the files of the code](#the-code). The results are in the [technical report](https://amindarabi.github.io/repsr/report.html).

## Options
```bash
repsr {fused,ipsr,psr} points.ply [options]
```
or, equivalently, `python -m repsr {fused,ipsr,psr} points.ply [options]`. `repsr <command> --help` lists the options of a command with their defaults. Points with coordinates which are not numbers are left out.

The input can be a `.ply`, `.pcd`, `.xyz`, `.xyzn`, `.xyzrgb` or `.pts` file. `psr` finds normals in `.ply`, `.pcd` and `.xyzn` files; a text file with six columns, the points and their normals, needs the ending `.xyzn`. Read other formats, such as `.las`, yourself, and use the [Python functions](#use-in-python). `fused` needs about 1 GB of memory for 100,000 points, and about 9 GB for a million.

The program saves in the output directory:
- the final mesh (`mesh.ply`)
- the points with their final normals (`normals.ply`; not for `psr`)
- with `-s`, the mesh of every iteration (`mesh_0.ply`, `mesh_1.ply`, ...) and the normals it was reconstructed from (`normals_0.ply`, ...). The last ones are the final ones again. At the same depth, the meshes of the iterations have about twice as many triangles as the final one, because every triangle votes for the new normals

A new run overwrites these files. If it has fewer iterations than an earlier one, the other files of the earlier run stay. To compare two results, give each run its own directory with `-o`.

For example, with a plot of 5 iterations and all the intermediate results:
```bash
repsr fused points.ply -p 5 -o results/ -s
```

### Options of all the commands
- `-o, --output`: Output directory (default: `out/`)
- `--depth`: Depth of the Poisson octree (default: 10; 8 for `psr`; at most 20). The octree stops refining where the points are sparse, but every further depth which is actually reached takes 2 to 3 times as much time and memory
- `-pw, --point-weight`: Screening weight of the Poisson reconstruction (default: 10, as the original iPSR; 2 for `psr`)
- `--scale`: Ratio between the reconstruction cube and the bounding box of the points, at least 1 (default: 1.1)
- `--boundary`: What happens on the border of the reconstruction cube (default: `dirichlet`)
  - `dirichlet`: the border is outside, as in the original iPSR. The mesh is always closed, and outliers do much less harm to `psr`
  - `neumann`: the border is free, as in Open3D. The mesh is open where it reaches the border: for [open surfaces](#open-surfaces) which span the whole cloud, like a terrain, or for a room seen from inside
- `-p, --plot`: Number of iterations to plot (default: 0)

`psr` needs normals in the input file. They should point outward: if they point inward, `psr` turns them around and says so. A few dozen far outliers can hide this. With `--boundary neumann`, `psr` keeps inward normals, because a room which was scanned from inside has them. If the normals point to both sides, like the ones of `estimate_normals` in Open3D, the surface is wrong, and there is no message: use `fused` then, which does not need normals.

### Options of `ipsr` and `fused`
- `--init`: Method to estimate initial normals (default: `visibility`). From random normals, `fused` ends at about the same result, in more iterations, and so does `ipsr` on clean points; on noisy ones `ipsr` can end much worse. With `--boundary neumann`, half of the normals can end on the wrong side
  - `random`: uniform on the sphere
  - `estimate`: unoriented normals of the local planes (the normals of the input file, if any, are ignored); the one to use for [open surfaces](#open-surfaces)
  - `heuristic`: towards the nearest of a few random points of the bounding box (locally consistent, not an orientation)
  - `visibility`: the one of iPSR, the average direction towards the viewpoints (out of 26 around the points) which see the point, by hidden point removal; a point seen from none takes the normal of the nearest point which is seen. On large clouds, `fused` computes them for 20,000 points only (or a tenth of the points, if that is more), and the others take the normal of the nearest one
- `--seed`: Seed of the `random` and `heuristic` initial normals (default: not reproducible). The `visibility` and `estimate` ones do not depend on it
- `-i, --max-iter`: Maximum number of iterations (default: 30, as iPSR; 60 for `fused`, which nearly always stops much earlier)
- `-k, --k-neighbors`: Every triangle adds its normal to this number of nearest points (default: 10; of fewer than 160 points, at most a sixteenth). See "Choosing `k`" below
- `--threshold`: The iterations stop when the mean of the largest normal changes is below it (default: 0.175, as iPSR)
- `--stop-fraction`: Which part of the normal changes, the largest ones, `--threshold` looks at (default: 0.001 for `ipsr`, as the original; 0.01 for `fused`). A larger one stops earlier. On the 20 scans of the [technical report](https://amindarabi.github.io/repsr/report.html), 0.01 gives the same result as 0.001 in fewer iterations; 0.1 loses 0.1 points of IoU (the overlap with the true shape, in percent) on average and 1.5 on the worst scan
- `-fpw, --final-point-weight`: Screening weight of the final mesh only (default: the point weight; at most 2 for `fused` when it finds noise). For noisy points, a lower one than during the iterations gives a smoother and more accurate surface from the same normals, as in section 6.2 of the iPSR paper; on clean points it loses detail
- `-s, --save-iters`: Save intermediate iteration meshes and normals
- `-w, --weighted`: Use weighted normal updating, an extension of iPSR: the area-weighted normal of every face is divided by the distance between the point and the face

**Choosing `k`.** The default of 10 is a compromise. In our tests with `fused` on these scans:
- **Clean points**: a smaller `k` keeps more detail, and a larger screening weight of the final mesh follows the points better. On the 15 clean ones, `-k 5 -fpw 40` gains 1.1 points of IoU on average, and `-k 20` loses 0.7. Do not use `-k 5 -fpw 40` on noisy points: on the 5 noisy scans it loses 3.6 points.
- **Noisy points**: a larger `k` with the weighted update (`-k 20 -w`) does not help on average. What matters is the depth (see [Noisy points](#noisy-points)).

### Options of `fused`
- `--noise`: Standard deviation of the noise of the points, in their unit (default: estimated from the points; 0 for no limit on the depth)
- `--keep-outliers`: Use all the points

## Noisy points
In octree cells smaller than the noise, the surface follows the noise and its normals are wrong. So `fused` estimates the noise of the points first. When it finds some:
- the cells of the iterations are at least 1.6 times as wide as the standard deviation of the noise;
- the final mesh is one octree depth finer, with a screening weight of at most 2.

Light noise, between about 0.2 and 0.75 times the distance between the points, needs no larger cells. Often only the final mesh changes then: its screening weight is at most 2. But on scans, noise from about 0.4 times this distance on is mostly found like stronger noise, and measured about 1.1 to 1.4 times too high. Then the cells get larger, too, and a smaller `--noise` can bring back thin parts. `fused` only looks for light noise in clouds of at least 10,000 points, because the detail of a smaller one can look the same. If fine detail of a larger one gets lost, `-fpw 10` brings it back.

The progress bar shows the depth and the noise. The estimate is one number for the whole cloud, and it can be wrong. Give the standard deviation yourself with `--noise` then:
- a larger value when the surface is still rough. The estimate is good for Gaussian noise which is larger than about 0.75 times the distance between the points. It can be much too low when the points fill a layer around the surface evenly;
- `--noise 0` switches the limit off, for example when points on a regular grid (the centers of voxels) or a very thin wall are taken for a noisy layer;
- half of the estimated value helps when parts of a thin shape are missing: walls which are only 3 to 4 times as thick as the noise can get lost in the large cells.

`ipsr` does not do this. For noisy points, give it a lower depth, as the authors of iPSR recommend:
```bash
repsr ipsr noisy_points.ply --depth 7 -fpw 2
```

## Outliers
`fused` leaves out the points which are not on the surface: those which are much farther from their neighbors than the other points, and are alone or fill a volume together with the ones around them. They get the normal of the nearest other point. The progress bar shows how many were left out. Outliers very close to the surface are not found. They hardly change the shape, but can leave small loose pieces next to it. A part which is sampled much more sparsely than the rest, and is noisy too, can be taken for outliers: if the progress bar shows outliers in a cloud which should have none, compare the result with that of `--keep-outliers`.

## Open surfaces
By default every mesh is closed. This is right for an object, even when a part of it was not seen, but not for a surface which spans the whole cloud, like a terrain or a single wall: it becomes a closed slab with half of the normals on the wrong side. For these, use
```bash
repsr fused terrain.ply --boundary neumann --init estimate
```
`ipsr` has the same options. The default initial normals point towards where a point is seen from, and such a surface is seen from both sides, so they do not help there. Which side is "outside" is arbitrary for an open surface.

On 28 noisy clouds of 8 open shapes which we generated, these options put 97% of the normals on one side, and the defaults 92%. They are not better on every cloud: one cloud of an open tube fell from 99% to 68%. If a result looks wrong, compare it with the default.

## Use in Python
```python
import open3d as o3d
import repsr

points = o3d.io.read_point_cloud("points.ply")
meshes, normals = repsr.fused_iterative_reconstruction(points)
# or, with iPSR:
# meshes, normals = repsr.iterative_poisson_reconstruction(points)
```
Both return the mesh of every iteration (the last one is the result) and the normals. All the parameters are in the [documentation of the functions](https://amindarabi.github.io/repsr/repsr.html#api).

[`repsr/psr.py`](https://github.com/AminDarabi/repsr/blob/main/repsr/psr.py) re-implements screened Poisson surface reconstruction with NumPy and SciPy only. It follows the discretization of the official code: adaptive octree with density-dependent depth, quadratic B-spline normal field, hierarchical trilinear basis with depth-weighted screening, solution from coarse to fine, and surface extraction without cracks between cells of different sizes. Different are the density of the points, which comes from their nearest neighbors, the unknowns (only near the points), the solver of the linear systems (conjugate gradients), the vertices of the mesh (linear interpolation), and the default border condition (Dirichlet, as in iPSR). The grid of every depth is stored in bricks of 8×8×8 nodes, and the finer ones only have the bricks near the points ([`repsr/bricks.py`](https://github.com/AminDarabi/repsr/blob/main/repsr/bricks.py)). The same small matrices work on all the bricks, so no matrix of a whole grid is stored. It takes and returns arrays, and the normals must point outward: only the command turns them around.
```python
import numpy as np

vertices, triangles, densities = repsr.poisson_reconstruction(
    np.asarray(points.points), normals[-1], depth=8)
```

## What is `fused`?
iPSR repeats two steps: reconstruct the surface from the current normals with PSR, then update the normals from that surface. The original runs PSR as a black box, so every iteration rebuilds the octree, the density estimate and the linear systems, although only the normals change.

Fused iPSR keeps these two steps, and changes how they run:
1. **Build once.** Everything that depends only on the point positions is built one time: samples, density, octree, the linear systems, and the matrices that spread the normals on the grids. (Once more for the final mesh, when it has another depth or screening weight: for noisy points, or with `-fpw`.) An iteration spreads the normals, solves starting from the previous solution, extracts the surface and updates the normals.
2. **Noise and outliers.** The noise of the points limits the depth of the iterations, and the points which are not on the surface are left out (see [Noisy points](#noisy-points) and [Outliers](#outliers)).

As in the original iPSR, the indicator function is zero on the boundary of the domain (Dirichlet). This fixes which side is outside, so the loop also converges from random normals (`--init random`). `repsr ipsr` does the same on clean points.

Both start from the visibility-based normals of iPSR by default. On closed shapes `fused` does not need them: it ends at about the same result from random normals. But they save iterations, and give the same result at every run.

The normal update is that of iPSR: every face adds its area-weighted normal to its k nearest samples (the points, but the ones in the same cell of the finest depth count as one). The loop stops when the average of the largest 0.1% of the normal changes is below 0.175 in iPSR and `ipsr`, and that of the largest 1% in `fused`: on noisy points a few normals keep changing for a long time, without an effect on the surface.

The [technical report](https://amindarabi.github.io/repsr/report.html) explains the method in detail.

## The code
| File | What is in it |
|---|---|
| [`fused.py`](https://github.com/AminDarabi/repsr/blob/main/repsr/fused.py) | `repsr fused`: the loop of iPSR inside the solver |
| [`ipsr.py`](https://github.com/AminDarabi/repsr/blob/main/repsr/ipsr.py) | `repsr ipsr`: the loop around the solver |
| [`psr.py`](https://github.com/AminDarabi/repsr/blob/main/repsr/psr.py) | `repsr psr`: the Poisson solver, and the extraction of the surface |
| [`bricks.py`](https://github.com/AminDarabi/repsr/blob/main/repsr/bricks.py) | The grids of the solver, stored in bricks of 8×8×8 nodes, and what is done on them |
| [`utility.py`](https://github.com/AminDarabi/repsr/blob/main/repsr/utility.py) | The initial normals, the noise, the outliers, the threads, and small functions for meshes |
| [`_solver.py`](https://github.com/AminDarabi/repsr/blob/main/repsr/_solver.py) | What the three commands share: their common options, reading the points, saving and plotting the results |
| [`_cli.py`](https://github.com/AminDarabi/repsr/blob/main/repsr/_cli.py) | The base class of the commands |
| [`__main__.py`](https://github.com/AminDarabi/repsr/blob/main/repsr/__main__.py) | The start of the program, which chooses the command |
| [`__init__.py`](https://github.com/AminDarabi/repsr/blob/main/repsr/__init__.py) | The Python functions of the package, and its version |
