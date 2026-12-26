# repsr: surface reconstruction from point clouds without normals

![Points of the Stanford Armadillo with random normals, and the surface which repsr fused reconstructs from them in 5 iterations](docs/images/point-cloud-to-mesh-without-normals.gif)

**`repsr` turns a point cloud into a mesh, also when the points have no normals.** It is a simple, hackable Python re-implementation of Poisson surface reconstruction (PSR) and iterative Poisson surface reconstruction (iPSR), with `fused`, a faster version of iPSR which also handles noise and outliers. There is nothing to compile, and no GPU or training is needed.

| Command | For points | What it is |
|---|---|---|
| [`repsr fused`](repsr/fused.py) | without normals | a modified iPSR, with the loop inside the solver. **Start with this one** |
| [`repsr ipsr`](repsr/ipsr.py) | without normals | iPSR: it runs PSR in a loop and estimates the normals on the way |
| [`repsr psr`](repsr/psr.py) | with normals | screened PSR, with the same discretization as the official C++ code |

Each one is in one Python file which you can read and change.

## Installation
With Python 3.10 or later:
```bash
pip install git+https://github.com/AminDarabi/re_ipsr
```
To change the code, clone the repository and run `pip install -e .` in it.

## Quick start
```bash
repsr fused points.ply
```
This saves the mesh in `out/mesh.ply`, and the points with their estimated normals in `out/normals.ply`. The input is a point cloud file which Open3D can read (`.ply`, `.pcd`, `.pts`, `.xyz` or `.xyzn`). Add `-p 5` to look at 5 of the iterations.

The same in Python, with points of the Stanford Bunny:
```python
import open3d as o3d
import repsr

bunny = o3d.io.read_triangle_mesh(o3d.data.BunnyMesh().path)  # a download, once
points = bunny.sample_points_uniformly(30_000)

meshes, normals = repsr.fused_iterative_reconstruction(points)
o3d.visualization.draw_geometries([meshes[-1].compute_vertex_normals()])
```

## Options for difficult points
The defaults are fine for most closed objects. If the result is not good, try these:

| Problem | Add to `repsr fused points.ply` |
|---|---|
| The surface is rough, because the noise was not found | `--noise 0.01`: the standard deviation of the noise, in the unit of your points |
| Thin walls of noisy points are missing | `--noise` with half of the value which the progress bar shows |
| The surface is open, like a terrain or a single wall | `--boundary neumann --init estimate` |
| The points are very clean, and you want more detail | `-k 5 -fpw 40` |

All the options are explained in [Options, method and results](docs/index.md#options).

## Results
On clean points, `fused` gives about the same surface as `ipsr`, in about a third of the time:

![repsr ipsr and repsr fused side by side on the same 100,000 points: ipsr needs 71 seconds, fused 23 seconds](docs/images/ipsr-vs-fused.gif)

It is also much more robust. Here are both with their default options:

![Reconstruction of noisy points and of points with 10% outliers: rough or wrong with repsr ipsr, clean with repsr fused](docs/images/noisy-points-and-outliers.png)

With the right options, `ipsr` is as good on this noise (here `--depth 6 -fpw 2`), but you have to find them yourself.

| | Points | `repsr ipsr` | `repsr fused` |
|---|---|---|---|
| Overlap with the true shape (IoU) | 20 scans, clean and noisy | 82.6% | **82.8%** |
| | 10 scans with outliers | 21% | **88%** |
| Normals on the correct side | 19 clouds, clean | 98.8% | 98.8% |
| | 19 clouds, medium noise | 96.1% | **96.8%** |
| | 19 clouds, high noise | 90.8% | **94.5%** |
| Mean time on a laptop | 20 scans | 14 s | **1.5 s** |
| | 19 clouds, clean | 56 s | **17 s** |

The scans (1,200 to 29,000 points) are from the reconstruction benchmark of Berger et al. The clouds (100,000 points) are from the test set of PCPNet; on the noisy ones, `ipsr` got the depth which `fused` found. [More results](docs/index.md#results).

`repsr psr` takes about twice as long as the C++ version in Open3D, on clouds of 100,000 points.

## How it works
![Points of the Stanford Bunny with random normals, and the surface of every iteration of repsr ipsr](docs/images/ipsr-iterations.gif)

iPSR repeats two steps: reconstruct a surface from the current normals with PSR, then take better normals from that surface. It works even from random normals, as here; by default, the commands start from a better guess.

The original iPSR rebuilds everything in every iteration, although only the normals change. `fused` builds the octree and the linear systems once, and starts every solve from the previous solution. It also estimates the noise to choose the size of the octree cells, and leaves out the points which are not on the surface. [More about the method](docs/index.md#what-is-fused).

## Limits
- Thin walls with few points are reconstructed badly by both.
- The noise is estimated well when it is Gaussian. For other noise, `--noise` may be needed.
- A clean cloud of 100,000 points needs about 3 GB of memory with `fused`, and 2 GB with `ipsr`.

## Tests
The tests reconstruct an analytic torus, also with noise and outliers, and run the commands:
```bash
python -m unittest discover -s tests
```

## Acknowledgment
This project started as my course project in [Geometric Modeling and Shape Analysis (IFT6113)](https://www-labs.iro.umontreal.ca/~bmpix/teaching/6113), taught by Prof. [Mikhail Bessmeltsev](http://www-labs.iro.umontreal.ca/~bmpix/) at the Université de Montréal in Fall 2024, and I have developed it further since then. I really appreciate Mikhail for the awesome course and his great presentation. It helped me dive into the field and learn a lot!

The code is an independent implementation of the methods of these papers:
- **PSR:** Michael Kazhdan, Matthew Bolitho and Hugues Hoppe, *Poisson Surface Reconstruction*, 2006, and Michael Kazhdan and Hugues Hoppe, *Screened Poisson Surface Reconstruction*, 2013 ([project page](http://www.cs.jhu.edu/~misha/Code/PoissonRecon/Version8.0/), [code](https://github.com/mkazhdan/PoissonRecon))
- **iPSR:** Fei Hou, Chiyu Wang, Wencheng Wang, Hong Qin, Chen Qian and Ying He, *Iterative Poisson Surface Reconstruction (iPSR) for Unoriented Points*, 2022 ([project page](https://lcs.ios.ac.cn/~houf/pages/ipsr/index.html), [code](https://github.com/houfei0801/ipsr))

The Poisson solver follows the design of the official PoissonRecon, which is also used, through Open3D, for the final mesh of `--watertight`.

The Bunny and the Armadillo are models of the [Stanford Computer Graphics Laboratory](https://graphics.stanford.edu/data/3Dscanrep/), and the points in the pictures were sampled by the authors of PCPNet (Guerrero et al.).

## License
[BSD 2-Clause](LICENSE)
