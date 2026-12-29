# Point clouds to surfaces, without normals

repsr is a simple Python implementation of Poisson surface reconstruction (PSR), iterative PSR (iPSR) and fused iPSR, a faster variant for noise and outliers. It is easy to use, read and hack. There is nothing to compile, and no GPU or training is needed.

```bash
pip install git+https://github.com/AminDarabi/repsr
```

<figure>
  <picture>
    <source media="(prefers-reduced-motion: reduce)" srcset="images/point-cloud-to-mesh-without-normals-still.webp">
    <img src="images/point-cloud-to-mesh-without-normals.webp" width="800" height="400" alt="Points of the Stanford Armadillo with random normals, and the surface which repsr fused reconstructs from them in 5 iterations">
  </picture>
  <figcaption>100,000 points with random normals, and their surface after every iteration of <code>repsr fused</code>. After 5 iterations, all the normals point <span class="out">outward</span> instead of <span class="in">inward</span>.</figcaption>
</figure>

## Three commands

| Command | What it does |
|---|---|
| [`repsr fused`](https://github.com/AminDarabi/repsr/blob/main/repsr/fused.py) | For points without normals. A faster iPSR, with the loop inside the solver, which also handles noise and outliers. **Start with this one.** |
| [`repsr ipsr`](https://github.com/AminDarabi/repsr/blob/main/repsr/ipsr.py) | For points without normals. It runs PSR in a loop and estimates the normals on the way. |
| [`repsr psr`](https://github.com/AminDarabi/repsr/blob/main/repsr/psr.py) | For points with normals which point outward. Screened PSR, with the same discretization as the official C++ code. |

Each one is in one Python file which you can read and change. All three use the solver in `psr.py`, and its grids are in [one more file](https://github.com/AminDarabi/repsr/blob/main/repsr/bricks.py).

## Quick start

### In the terminal

```bash
repsr fused points.ply
```

This saves the mesh in `out/mesh.ply`, and the points with their normals in `out/normals.ply`. You need Git and Python 3.10 to 3.14: Open3D, which repsr uses, is not available for newer versions yet. On Linux without a desktop, Open3D also needs `sudo apt-get install libegl1 libgl1 libgomp1 libx11-6`.

### In Python

```python
import open3d as o3d
import repsr

points = o3d.io.read_point_cloud("points.ply")
meshes, normals = repsr.fused_iterative_reconstruction(points)
o3d.io.write_triangle_mesh("mesh.ply", meshes[-1])
```

### If the result is not good

| Problem | Add to `repsr fused points.ply` |
|---|---|
| The surface is rough, because the noise was not found | `--noise 0.01`: the standard deviation of the noise, in the unit of your points |
| Thin walls of noisy points are missing | `--noise` with half of the value which the progress bar shows |
| The surface is open, like a terrain or a single wall | `--boundary neumann --init estimate` |
| The points are very clean, and you want more detail | `-k 5 -fpw 40` |

The [guide](repsr.html#options) explains all the options.

<h2 id="results">The same surface in less time</h2>

On clean points, `fused` gives about the same surface as `ipsr`, but it builds the octree and the linear systems only once.

<figure>
  <div class="labels"><span>repsr ipsr, 71 s</span><span>repsr fused, 23 s</span></div>
  <picture>
    <source media="(prefers-reduced-motion: reduce)" srcset="images/ipsr-vs-fused-still.webp">
    <img loading="lazy" src="images/ipsr-vs-fused.webp" width="800" height="420" alt="repsr ipsr and repsr fused side by side on the same 100,000 points: ipsr needs 71 seconds, fused 23 seconds">
  </picture>
  <figcaption>The same 100,000 points and the same random start, on a laptop, shown at 10 times the real speed. The bars are the time. Recorded with version 0.3.1: both are faster now, <code>ipsr</code> more than <code>fused</code>.</figcaption>
</figure>

## Noise and outliers

`fused` estimates the noise to choose the size of the octree cells, and leaves out the points which are not on the surface.

<figure>
  <div class="labels"><span>Points</span><span>repsr ipsr</span><span>repsr fused</span></div>
  <img loading="lazy" src="images/noisy-points-and-outliers.webp" width="1200" height="800" alt="Reconstruction of noisy points and of points with 10% outliers: rough or wrong with repsr ipsr, clean with repsr fused">
  <figcaption>100,000 noisy points (top), and 100,000 points with 10% outliers (bottom), both with the default options. With <code>--depth 6 -fpw 2</code>, <code>ipsr</code> is as good on this noise, but you have to find these options yourself.</figcaption>
</figure>

| | | `ipsr` | `fused` |
|---|---|---|---|
| 20 scans, clean and noisy | Overlap with the true shape (IoU) | 82.5% | 82.8% |
| | Mean time on a laptop | 4.4 s | 1.0 s |
| 10 scans with outliers | Overlap with the true shape (IoU) | 21% | 88% |
| 19 clouds with high noise | Normals on the correct side | 80.0% | 94.5% |

Both ran with their default options. On noisy points, the cells of `ipsr` are smaller than the noise, and it needs all its 30 iterations. With the depth which `fused` found and `-fpw 2`, `ipsr` reaches 94.2% on the 19 clouds, but you have to find these options yourself. Thin walls with few points are reconstructed badly by both. The [technical report](report.html) has all the results, how they were measured, and the limits.

## How iPSR works

iPSR repeats two steps: reconstruct a surface from the current normals, then take better normals from that surface. It works even from random normals, as here. By default, the commands start from a better guess.

<figure>
  <picture>
    <source media="(prefers-reduced-motion: reduce)" srcset="images/ipsr-iterations-still.webp">
    <img loading="lazy" src="images/ipsr-iterations.webp" width="800" height="400" alt="Points of the Stanford Bunny with random normals, and the surface of every iteration of repsr ipsr">
  </picture>
  <figcaption>Every iteration of <code>repsr ipsr</code> on 100,000 points.</figcaption>
</figure>

[What `fused` does differently](repsr.html#what-is-fused)

## Credits

repsr started as a course project in Geometric Modeling and Shape Analysis, taught by Prof. Mikhail Bessmeltsev at the Université de Montréal. [Papers and acknowledgment](https://github.com/AminDarabi/repsr#acknowledgment)

The Bunny and the Armadillo are models of the [Stanford Computer Graphics Laboratory](https://graphics.stanford.edu/data/3Dscanrep/); their points were sampled by the authors of PCPNet.
