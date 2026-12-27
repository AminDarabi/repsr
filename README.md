# repsr

**Surface reconstruction from point clouds, with or without normals, in simple Python.**

[![Website](https://img.shields.io/badge/Website-0b5cc4)](https://amindarabi.github.io/repsr/) [![Guide](https://img.shields.io/badge/Guide-0b5cc4)](https://amindarabi.github.io/repsr/repsr.html) [![Python API](https://img.shields.io/badge/Python_API-0b5cc4)](https://amindarabi.github.io/repsr/repsr.html#api)

![Points of the Stanford Armadillo with random normals, and the surface which repsr fused reconstructs from them in 5 iterations](docs/images/point-cloud-to-mesh-without-normals.webp)

*100,000 points with random normals (blue: inward, sand: outward), and their surface after every iteration of `repsr fused`.*

`repsr` is an implementation of Poisson surface reconstruction (PSR) and iterative Poisson surface reconstruction (iPSR) which is easy to use, read, understand and hack. It also introduces `fused`, a faster iPSR which adapts to the noise and leaves out outliers. There is nothing to compile, and no GPU or training is needed.

| Command | For points | What it is |
|---|---|---|
| [`repsr fused`](repsr/fused.py) | without normals | fused iPSR, introduced here: faster, and made for noise and outliers too. **Start with this one** |
| [`repsr ipsr`](repsr/ipsr.py) | without normals | iPSR: it runs PSR in a loop and estimates the normals on the way |
| [`repsr psr`](repsr/psr.py) | with normals | screened PSR, with the same discretization as the official C++ code |

On clean points, `fused` gives about the same surface as `ipsr` in about a third of the time. On scans with outliers, it overlaps 88% with the true shape, and `ipsr` 21%. See the [results](https://amindarabi.github.io/repsr/#results) and the [technical report](https://amindarabi.github.io/repsr/report.html).

## Installation
With Python 3.10 or later:
```bash
pip install git+https://github.com/AminDarabi/repsr
```

## Quick start
```bash
repsr fused points.ply
```
This saves the mesh in `out/mesh.ply`, and the points with their normals in `out/normals.ply`. In Python:
```python
import open3d as o3d
import repsr

points = o3d.io.read_point_cloud("points.ply")
meshes, normals = repsr.fused_iterative_reconstruction(points)
o3d.io.write_triangle_mesh("mesh.ply", meshes[-1])
```

The [guide](repsr/README.md) explains all the options, the method and the files of the code.

To run the tests, clone the repository, and run `pip install -e ".[test]"` and `pytest` in it.

## Acknowledgment
This project started as my course project in [Geometric Modeling and Shape Analysis (IFT6113)](https://www-labs.iro.umontreal.ca/~bmpix/teaching/6113), taught by Prof. [Mikhail Bessmeltsev](http://www-labs.iro.umontreal.ca/~bmpix/) at the Université de Montréal in Fall 2024, and I have developed it further since then. I really appreciate Mikhail for the awesome course and his great presentation. It helped me dive into the field and learn a lot!

The code contains an independent implementation of the methods of these papers:
- **PSR:** Michael Kazhdan, Matthew Bolitho and Hugues Hoppe, *Poisson Surface Reconstruction*, 2006, and Michael Kazhdan and Hugues Hoppe, *Screened Poisson Surface Reconstruction*, 2013 ([project page](http://www.cs.jhu.edu/~misha/Code/PoissonRecon/Version8.0/), [code](https://github.com/mkazhdan/PoissonRecon))
- **iPSR:** Fei Hou, Chiyu Wang, Wencheng Wang, Hong Qin, Chen Qian and Ying He, *Iterative Poisson Surface Reconstruction (iPSR) for Unoriented Points*, 2022 ([project page](https://lcs.ios.ac.cn/~houf/pages/ipsr/index.html), [code](https://github.com/houfei0801/ipsr))

`fused` is my own extension of iPSR.

The Poisson solver follows the design of the official PoissonRecon, which is also used, through Open3D, for the final mesh of `--watertight`.

The Armadillo is a model of the [Stanford Computer Graphics Laboratory](https://graphics.stanford.edu/data/3Dscanrep/), and its points were sampled by the authors of PCPNet (Guerrero et al.).
