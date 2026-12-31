# Fused iPSR: iterative Poisson surface reconstruction for noisy points and outliers

<!--
Before the release:
- Freeze the code. Then measure everything which is marked TODO, and the
  numbers which are already here once more, all with the same version.
- Put this version in repsr/__init__.py, CITATION.cff (there also
  "date-released", and the DOI of the program) and section 5.1, with the
  versions of Python, NumPy, SciPy and Open3D.
- The main numbers in the abstract. The new numbers also in README.md,
  repsr/README.md and docs/home.md.
- The date at the top, the year in the BibTeX entry, and the DOI, reserved on
  Zenodo, in section 8.
- docs/template/module.html.jinja2: remove "noindex", and add the citation_*
  tags of Google Scholar. Make the PDF.
- A link to this report in the bar of the website
  (docs/template/frame.html.jinja2) and in the tags of README.md.
- Remove the note "This is a draft", and what is said about version 0.3.1 in
  docs/home.md.
- Make figure 1 (also in docs/home.md) again, and record the animation of
  ipsr and fused in docs/home.md: its times are also in its labels and its
  description.
-->

**[Amin Darabi](https://orcid.org/0009-0006-9199-7353)** · Technical report, not peer reviewed · December 2026

> **This is a draft.** The numbers are from version 0.4.0. Version 0.4.3 gives the same results on all the clouds of sections 5.2 and 5.3, except for smoother final meshes on low noise, and it measures the noise faster: on the clouds with medium and high noise, it takes 1.8 s and 1.5 s instead of 2.1 s and 2.0 s (table 5). The figures and the table which are marked TODO are planned, but not measured yet. Just before the release, all the numbers will be measured once more with the same version of the code.

## Abstract
Poisson surface reconstruction (PSR) turns points with normals into a surface. Iterative PSR (iPSR) does not need the normals: it reconstructs a surface, takes better normals from it, and repeats. This works well on clean points. But every iteration starts from scratch, the octree depth has to be chosen by hand for noisy points, and many outliers break the reconstruction. We present *fused iPSR*. It runs the loop inside the Poisson solver, and builds everything that depends only on the positions of the points once. It measures the noise of the points and chooses the octree depth from it. And it finds the points which are not on the surface and leaves them out. Fused iPSR is part of repsr, an open implementation of PSR and iPSR in Python, which needs no GPU and no training. We compare it with our own implementation of iPSR, and switch off its parts one at a time to see what each of them brings. On 20 scans, both reach about the same overlap with the true shape (82.8% and 82.5%), and fused iPSR takes 1.0 s on average instead of 4.4 s. On 10 scans with outliers, it reaches 88% instead of 21%. On 19 clouds with strong noise, 94.5% of its normals are on the correct side, and 80.0% of those of iPSR. With the depth which fused iPSR found, iPSR reaches 94.2%.

## 1 Introduction
Scanners and photos give points, not surfaces. PSR [1, 2] is one of the most used methods to get a surface from them, but it needs a normal at every point, and all the normals must point to the same side. Finding this side is the hard part. iPSR [3] solves it in a simple way: it starts from rough or even random normals, reconstructs a surface, and takes the next normals from this surface.

This report describes repsr, which has PSR, iPSR and a new variant, fused iPSR. Its contributions are:

1. **The loop runs inside the solver** (section 4.1). Only the normals change between two iterations, so the octree and the linear systems are built once.
2. **The octree depth follows the noise** (section 4.2). The noise is measured from the points, and no depth has to be chosen by hand.
3. **Outliers are left out** (section 4.3), while parts of the surface with few points are kept.
4. **An implementation which is made to be read** (section 3). The solver is one Python file, with its grids in another one, and each loop is a short file of its own. PSR follows the discretization of the official C++ code.
5. **Ablations** (section 5.4), and a list of the ideas which did not work (section 6).

**What we compare.** We compare fused iPSR only with our own implementation of iPSR. Both use the same solver and the same language, so a difference between them comes from the method. We did not run the program of the authors of iPSR, so this report says nothing about its speed or its quality.

**Related work.** Newer methods without training, such as WNNC [11] and DWG [12], find the normals with winding numbers. For noisy points, Xiao et al. [13] try smaller and smaller octree depths until iPSR converges well. Fused iPSR measures the noise instead, and runs once.

## 2 Background
**PSR** looks for the indicator function $\chi$ of the shape: 1 inside and 0 outside. Its gradient is zero except at the surface, where it points inward. So PSR spreads the inward normals of the points into a smooth vector field $V$, and looks for the function whose gradient is the closest to it. Screened PSR [2] also asks the surface to pass through the points $p_i$:

$$E(\chi)=\int\lVert\nabla\chi-V\rVert^2+\alpha w\sum_i\left(\chi(p_i)-\tfrac12\right)^2$$

The screening weight $\alpha$ says how closely the surface follows the points, and $w$ depends on their density. The function is stored on an octree, which is fine near the points and coarse elsewhere. The surface is where $\chi$ has its mean value at the points.

**iPSR** repeats two steps:

1. Reconstruct the surface from the current normals with PSR.
2. Every triangle adds its normal, times its area, to its $k$ nearest samples. The sums, scaled to length one, are the new normals.

The samples are the points, but the ones in the same cell of the finest depth count as one. iPSR stops when the normals hardly change. Its authors report 5 to 30 iterations, even from random normals [3].

## 3 PSR and iPSR in Python
[`psr.py`](https://github.com/AminDarabi/repsr/blob/main/repsr/psr.py) implements screened PSR with NumPy and SciPy, without compiled code of its own. It follows the discretization of the official code: an octree whose depth depends on the density of the points, a normal field of quadratic B-splines, trilinear functions at every depth, screening weighted by depth, and a solution from coarse to fine. Some parts are different:

- The density comes from the 16 nearest neighbors of every point.
- The grid of every depth is stored in bricks of 8×8×8 nodes. Beyond depth 5, only the bricks near the points exist.
- The linear systems are solved with conjugate gradients, and without their matrices: the same small matrix works on all the bricks. The official code uses Gauss-Seidel sweeps, and keeps only a few slices of a matrix in memory.
- The unknowns are at the corners of the cells within two cells of a point.
- The vertices of the mesh are placed by linear interpolation on the edges of the cells. The official code also uses the derivatives of $\chi$, unless its option `--linearFit` is given.
- The default border condition is Dirichlet: $\chi$ is 0 on the border of the box around the points. So the outside is always outside, and the mesh is closed. With the Neumann condition, turning all the normals around gives the same energy, and whole regions can settle on the wrong side.

The surface is extracted on the leaves of the octree. Where cells of different sizes meet, both sides use the same vertices, as in [4], so the mesh has no cracks. In the loop of iPSR, every polygon is filled with triangles around its center, because every triangle votes for the new normals. The final mesh has half as many triangles, about as many as the one of the official code.

[`ipsr.py`](https://github.com/AminDarabi/repsr/blob/main/repsr/ipsr.py) runs this solver in a loop, as a black box, with the update of the normals and the default parameters of iPSR. It is the baseline of this report. The program of the authors uses second-order functions and double precision, and starts from random normals. `ipsr.py` uses the functions and the precision of `psr.py`, and starts from the visibility normals which the paper describes (`--init random` gives random ones).

## 4 Fused iPSR
[`fused.py`](https://github.com/AminDarabi/repsr/blob/main/repsr/fused.py) keeps the idea of iPSR and changes how it runs:

**Table 1.** iPSR and fused iPSR, with their default options.

| | iPSR | Fused iPSR |
|---|---|---|
| Octree, density and linear systems | built in every iteration | built once, and once more for the final mesh of noisy points |
| Every solution starts from | zero | the previous solution |
| Octree depth | from the density of the points | from their density and their noise |
| Outliers | used like the other points | found and left out |
| Stops when this mean is below 0.175 | the largest 0.1% of the normal changes | the largest 1% |
| Iterations at most | 30 | 60 |
| Final mesh of noisy points | as in the loop | one depth finer, with less screening |

### 4.1 Build once, solve many times
The normals enter the linear systems of PSR only on the right-hand side, and linearly. At every depth $d$ of the octree, the unknown coefficients $x_d$ solve

$$A_d x_d=R_d n+s_d-C_d x_{\mathrm{coarser}}$$

Here $n$ are the normals of all the samples, $A_d$ holds the gradient and the screening terms, $s_d$ is the constant part of the screening, and $C_d$ takes the solution of the coarser depths into account. $A_d$, $R_d$, $C_d$ and $s_d$ depend only on the positions of the points. So fused iPSR prepares them once for all the iterations: the octree, the weights which spread the normals on the grids, and the screening terms. The rest are a few small matrices, the same for every brick. An iteration spreads the normals, solves the systems starting from the previous solution, extracts the surface and updates the normals. The discretization stays the one of `psr.py`.

### 4.2 The depth follows the noise
In cells smaller than the noise, the surface follows the noise. It folds around single points, and its normals are wrong. PSR refines the octree where the points are dense, whether they are noisy or not. The authors of iPSR advise a smaller depth for noisy points, but the user has to choose it.

Fused iPSR leaves out the outliers (section 4.3), and then measures the noise of the other points. Around a point of a smooth surface, the number of neighbors within a distance $r$ grows as $r^2$. Inside a thick layer of noise, it grows as $r^3$. For Gaussian noise with a standard deviation $\sigma$, the heights of two points over the surface differ by $z\sim\mathcal{N}(0,2\sigma^2)$, and the number of neighbors is

$$N(r)\propto\mathrm{E}\left[\max\left(r^2-z^2, 0\right)\right]$$

The ratio $N(r)/N(r/2)$ is 4 without noise, and close to 8 when the noise is much larger than $r$. In between, it gives $\sigma/r$. We count the neighbors around 3,000 points, in a ball which holds 20 to 30 of them, or in a larger one if the ratio is too close to 8. With the point itself counted in both numbers, a ratio below 4.7 counts as clean.

Three rules avoid false alarms:

- **Scan lines and other patterns:** if the nearest neighbors of the points are close to a plane, there is no noise, whatever the ratio is.
- **Thin walls:** the two sides of a wall look like one thick layer. So when there seems to be noise, only the neighbors which are seen from the same side are counted again. If these show none, there are three cases. When the first result is more than the next rule allows, it is the distance of the two sides, and there is no noise. When the nearest neighbors are closer to a plane than in a layer of noise, there is less noise than balls of this size can tell. This happens in sparse scans of fewer than 10,000 points. The first result is 1.1 to 2 times too high there, so it is divided by 1.4. In larger clouds it is mostly right. Else the first result stays. With `--boundary neumann`, all the neighbors count.
- **Thin walls again:** if the heights of the neighbors over their local plane form two groups, $\sigma$ is at most a quarter of the distance between the groups.

The loop then uses the largest depth whose cells are at least $1.6\sigma$ wide. The final mesh is one depth finer, with a screening weight of at most 2: it shows more detail, but does not follow every point.

Light noise, less than about 0.75 times the distance between the points, hardly changes these numbers of neighbors when the points are spread evenly, and needs no larger cells. But it makes the final mesh rough. So when no noise is found in a cloud of at least 10,000 points, we also fit a quadric to 1,500 points, each with those of its 15 nearest neighbors whose normals at the end of the loop are similar. Only the patches with at least 11 such neighbors count. When fewer than half of them do, the detail of the shape is as fine as the points, and we do not look for noise. If what is left (root mean square) is more than 10% of the root mean square distance of these points from their center, in three quarters of the patches, the final mesh gets a screening weight of at most 2, too. In smaller clouds, the detail of a shape can leave as much as noise does. Where the finest cells hold several points, light noise is averaged out, and the weight stays.

### 4.3 Outliers are left out
A point is a candidate when its 8th neighbor is more than 3 times farther away than usual (the median). But a part of the surface with few points has such points too. So a candidate is only left out in two cases:

- it is alone, far from all its neighbors, or
- the candidates around it fill a volume, not a surface. Two measures must agree on this: their intrinsic dimension [6], which is 2 on a surface and 3 in a volume, and the thickness of their neighborhoods. Both are means over the 128 nearest candidates, because a single point says too little.

In the output, a point which was left out takes the normal of the nearest other point.

### 4.4 Start and stop
Both methods start from the visibility normals of iPSR: the mean direction towards the viewpoints around the shape from which a point is seen [5]. On large clouds, fused iPSR computes them for 20,000 points (or a tenth of the points, if that is more), and the other points take the normal of the nearest one.

Both stop when the mean of the largest normal changes is below 0.175. The change of a normal is the length of the difference between the new and the old one. iPSR looks at the largest 0.1% of the changes, and fused iPSR at the largest 1%: on noisy points a few normals keep changing for a long time, without an effect on the surface.

## 5 Experiments

### 5.1 Data and measures
**Table 2.** The test clouds.

| Set | Clouds | Points | Known |
|---|---|---|---|
| Scans of Berger et al. [7], as prepared by Sulzer et al. [8] | 20: five shapes; sparse, dense, noisy, and multi-view stereo style | 1,200 to 29,000 | the surface |
| The same five shapes with outliers, about 9% of the points | 10: without and with noise | 11,000 to 32,000 | the surface |
| Test set of PCPNet [9] | 108: 19 shapes, clean and with three levels of Gaussian noise; 16 of them with two uneven densities | 100,000 | the normals |
| New clouds (TODO, see table 8) | | | the surface |

- **IoU:** the volume which the mesh and the true shape share, divided by the volume of both together.
- **Correct normals:** the share of the points whose normal is on the correct side, less than 90 degrees away from the true one. For a noisy point of PCPNet, this is the normal which it had before the noise was added, so near edges and in thin walls, even the true surface does not reach 100%. For the scans, it is the normal of the nearest point of the true surface.
- **Time and memory:** every run is timed alone, on a laptop with an AMD Ryzen AI 7 350 (8 cores) and 32 GB of memory. Only the processor times in tables 6 and 7 come from runs where several ran at the same time. They are about 1.4 to 2.2 times as high as alone, so small differences mean nothing there.

All the options have their default values, unless a table says otherwise. The rules of section 4 were developed while looking at these clouds, so their results can be too good. Table 8 will repeat the comparison on new clouds.

### 5.2 Scans and outliers
**Table 3.** Mean over the 20 scans.

| | iPSR | Fused iPSR |
|---|---|---|
| IoU | 82.5% | 82.8% |
| Correct normals | 98.3% | 98.3% |
| Time | 4.4 s | 1.0 s |
| Peak memory | 239 MB | 193 MB |

On the 15 clean scans, both give about the same result, and fused iPSR is 1.3 to 2.6 times faster. On the 5 noisy scans it is better on average (IoU 83.8% against 82.4%) and 6 to 13 times faster. There, iPSR uses all its 30 iterations, in cells smaller than the noise.

Both reconstruct thin parts with few points badly. More than half of the lost volume is in one of the five shapes, `daratech`, whose walls are thinner than two distances between its points. The median IoU is 90% for iPSR and 91% for fused iPSR.

On the 10 scans with outliers, fused iPSR reaches an IoU of 88%, and iPSR 21%.

![Reconstruction of noisy points and of points with 10% outliers: rough or wrong with iPSR, clean with fused iPSR](images/noisy-points-and-outliers.webp)

**Figure 1.** The points (left), iPSR (middle) and fused iPSR (right), with their default options. Top: 100,000 noisy points. Bottom: 100,000 points with 10% outliers. With `--depth 6 -fpw 2`, iPSR is as good on this noise, but these options have to be found by hand.

> **Figure 2 (TODO). Outliers.** IoU against the share of outliers, from 0 to 30%, for iPSR, for fused iPSR, and for fused iPSR with `--keep-outliers`.

### 5.3 Larger and noisier clouds
**Table 4.** Correct normals on the test set of PCPNet. In the column "iPSR, depth given", iPSR got the depth which fused iPSR found for the cloud (mostly 6 on medium and 5 on high noise), and `-fpw 2`.

| | Clouds | iPSR | iPSR, depth given | Fused iPSR |
|---|---|---|---|---|
| Clean | 19 | 98.8% | | 98.8% |
| Low noise | 19 | 98.9% | | 99.0% |
| Uneven density, gradient | 16 | 98.9% | | 98.9% |
| Uneven density, stripes | 16 | 98.7% | | 98.7% |
| Medium noise | 19 | 94.4% | 96.8% | 96.8% |
| High noise | 19 | 80.0% | 94.2% | 94.5% |

**Table 5.** Mean time and peak memory per cloud. On medium and high noise, iPSR got the depth: with its default depth it is much slower.

| | iPSR | Fused iPSR |
|---|---|---|
| Time, clean | 13 s | 9.1 s |
| Time, medium noise | 3.2 s | 2.1 s |
| Time, high noise | 2.4 s | 2.0 s |
| Peak memory, clean | 711 MB | 905 MB |
| Peak memory, medium noise | 230 MB | 302 MB |

- **Clean points, low noise and uneven density** are handled well by both. One shape, `column_head`, stays at 77 to 83%. Without it, fused iPSR is at 99.2% or more on every cloud. This shape is made of overlapping parts: about a fifth of its points are on an inner surface buried under the ornaments, and their true normals point into the solid.
- **Low noise** hardly changes the normals of the points, but the final mesh gets rough. The lower screening weight (section 4.2, since version 0.4.1) makes it smoother: the mean cosine between its normals and the true ones, without their sign, rises from 0.89 to 0.96. This rule does not change any other cloud of tables 3 and 4.
- **Medium and high noise:** the smaller depth matters most, also for iPSR. When it gets this depth, it is about as good as fused iPSR; with its default depth it is much worse. So what fused iPSR adds on noisy points is that it finds the depth by itself. With the smaller depth, both methods reach 98% on 14 of the 19 clouds with medium noise and on 10 of those with high noise. On 21 of these 38 clouds, iPSR with the given depth is also faster, because fused iPSR first has to measure the noise.
- **The start** matters little for fused iPSR. From random normals, the means change by at most 0.8 points on the clean, medium and high noise clouds, and on the 20 scans.

> **Figure 3 (TODO). Depth and noise.** Correct normals against the noise, for iPSR at depths 5 to 10 and for fused iPSR. Next to it, the measured noise against the true one.

> **Figure 4 (TODO). Speed.** Time and peak memory against the number of points, from 10,000 to 1,000,000, and the time of each part of an iteration: right-hand side, solution, surface, normals.

### 5.4 Ablation
**Table 6.** Fused iPSR with one thing changed at a time. Each change is an option of the program, so everybody can repeat it. The estimate of the noise also depends on the outliers and on the border condition, so these rows get, with `--noise`, the value which the first row found. On points without noise, the second row only shows the effect of `-fpw 2`. The time of the rows with `--keep-outliers` and `--boundary neumann` does not contain the measurement of the noise, which is about half of the processor time of the first row on the noisy clouds of PCPNet, or more. With it, `--keep-outliers` would be at about 125%, and `--boundary neumann` at about 90%. The first three columns are the IoU on the scans, and the next three the correct normals on PCPNet, in percent. The last column is the processor time against the first row: the geometric mean of the ratios of the 87 clouds.

| Changed | Clean scans | Noisy scans | Outliers | Clean clouds | Medium noise | High noise | Iterations | Time |
|---|---|---|---|---|---|---|---|---|
| Nothing | 82.5 | 83.8 | 88.1 | 98.8 | 96.8 | 94.5 | 7.0 | 100% |
| `--noise 0 -fpw 2`: no depth limit from the noise | 80.7 | 84.0 | 87.4 | 98.8 | 94.6 | 79.6 | 19.2 | 550% |
| `--keep-outliers`: outliers are used too | 82.5 | 83.8 | 20.8 | 98.8 | 96.8 | 94.5 | 11.4 | 79% |
| `-fpw 10`: final mesh with the screening of the loop | 82.5 | 82.4 | 87.3 | 98.8 | 96.8 | 94.5 | 7.0 | 100% |
| `--stop-fraction 0.001`: stops as iPSR | 82.5 | 83.8 | 88.2 | 98.8 | 96.8 | 94.4 | 11.8 | 113% |
| `--stop-fraction 0.1`: stops earlier | 82.5 | 83.6 | 87.1 | 98.8 | 96.8 | 94.1 | 3.8 | 85% |
| `--boundary neumann` | 82.4 | 83.8 | 88.1 | 98.8 | 96.8 | 94.5 | 6.7 | 84% |
| `--init random --seed 0` | 82.6 | 84.5 | 88.5 | 99.0 | 96.5 | 93.7 | 9.9 | 131% |
| `--boundary neumann --init random --seed 0` | 82.0 | 84.4 | 81.8 | 96.8 | 95.1 | 89.0 | 28.0 | 276% |
| `-k 5`: fewer neighbors | 83.0 | 83.7 | 87.8 | 98.7 | 96.6 | 94.1 | 9.1 | 101% |
| `-k 20`: more neighbors | 81.8 | 83.5 | 87.8 | 98.9 | 96.9 | 94.2 | 6.1 | 104% |

Two rules matter most. When the outliers are used too, the IoU on those scans falls from 88% to 21%. Without the depth limit, the correct normals on high noise fall from 94.5% to 79.6%, and a run takes 5.5 times the processor time (geometric mean; all the runs together take 10.6 times as much). The border condition matters from random normals: on high noise, 93.7% of the normals end on the correct side with Dirichlet, and 89.0% with Neumann. The weaker screening of the final mesh helps on noisy points and costs detail on clean ones, so fused iPSR only uses it when it finds noise. The other changes move the means by about one point at most.

**Table 7.** From iPSR to fused iPSR, one step at a time: IoU on the scans and correct normals on PCPNet, in percent, and the mean processor time of all cores. It shows how much comes from the loop inside the solver, and how much from the rules for noise and outliers, which would help iPSR too. The program has no option for some of these steps: they are made with a script.

| Step | Noisy scans | Outliers | Medium noise | High noise | Iterations | Processor time |
|---|---|---|---|---|---|---|
| iPSR | 82.4 | 21.2 | 94.4 | 80.0 | 30.0 | 398 s |
| + outliers left out before the start | 82.4 | 87.3 | 94.4 | 79.9 | 27.6 | 391 s |
| + depth and final screening of fused iPSR | 83.8 | 88.2 | 96.8 | 94.2 | 12.4 | 18 s |
| + first normals from a part of the points, and a stop on the largest 1% of the changes, after at most 60 iterations | 83.7 | 88.1 | 96.8 | 94.5 | 8.5 | 14 s |
| + loop inside the solver: fused iPSR | 83.8 | 88.1 | 96.8 | 94.5 | 8.3 | 12 s |

On these clouds, nearly all of the gain comes from the two rules, and they would help iPSR in the same way. The loop inside the solver gives the same result in less time. It saves more on clean points, where the octree is deeper (table 5).

> **Figure 5 (TODO). Convergence.** Correct normals after every iteration, from the visibility start and from random normals, and where the loop stops when it looks at 0.1%, 1% or 10% of the changes.

### 5.5 New clouds
**Table 8 (TODO).** Clouds which were not used during the development: new shapes, new noise and new outliers, made after the code is frozen, and run once.

| | Clouds | IoU, iPSR | IoU, fused iPSR | Correct normals, iPSR | Correct normals, fused iPSR |
|---|---|---|---|---|---|
| Clean | | | | | |
| Light, medium and strong noise | | | | | |
| 1%, 5% and 20% outliers | | | | | |
| Noise and outliers | | | | | |
| Uneven density | | | | | |
| Thin walls | | | | | |

### 5.6 PSR alone
`repsr psr` took 33 to 54% of the time of the official C++ code in Open3D [10], on 4 clouds of 100,000 points at depths 8 and 10, and about the same memory. Both ran with their default border condition, which is Dirichlet for repsr and Neumann for Open3D. Open3D contains version 12 of the official code; we did not compare with newer versions.

**Table 9.** PSR alone, with the normals which come with the scans, at depth 8: IoU in percent, and the mean number of triangles on the 20 scans.

| | Clean scans | Noisy scans | Outliers | Triangles |
|---|---|---|---|---|
| `repsr psr` | 82.5 | 85.1 | 88.3 | 44,908 |
| `repsr psr --boundary neumann` | 82.1 | 85.2 | 73.9 | 44,987 |
| Open3D (Neumann) | 81.3 | 84.8 | 77.4 | 42,471 |

## 6 What did not work
We tried these changes with earlier versions of the code, and left them out:

- **Coarse stages before the fine one.** They helped from random normals, and in octrees which were too deep. With the depth from the noise, one stage gives about the same quality in less time.
- **Normals from local planes** instead of the votes of the triangles. They are better on small clean scans, but much worse already with light noise.
- **Normals from the gradient of the indicator function.** The surfaces were less accurate.
- **Less screening during the loop.** It loses accuracy on noisy points and with outliers. It only helps in the final mesh.
- **Cells which fit the noise exactly,** instead of the next power of two. No clear gain, and up to 1.8 times slower.
- **Judging an outlier by its own neighbors only.** This keeps outliers which are far away from the surface.
- **The median area of the points in the screening weight,** instead of the mean. It makes PSR more robust to outliers, but worse on all the unevenly sampled clouds.

## 7 Limits
- **Thin walls:** a wall which is only 3 to 4 times as thick as the noise can get lost in the large cells. Half of the measured noise, given with `--noise`, often helps then. Walls with too few points fail with both methods.
- **Other noise:** the measure is made for Gaussian noise, and it is one number for the whole cloud. It can be much too low when the points fill a layer evenly, and too high for points on a regular 3D grid. On scans, noise of 0.4 to 0.75 times the distance between the points is mostly found, too, and measured about 1.1 to 1.4 times too high. Then the cells can be too large.
- **Outliers:** a part with far fewer points than the rest, which is noisy too, can be taken for outliers.
- **Open surfaces,** such as a terrain, need `--boundary neumann --init estimate`, and even then not every shape succeeds.
- **Memory:** every triangle votes for its nearest points, and the mesh of every iteration is kept. A clean cloud of 100,000 points needs about 1 GB at depth 10 (table 5), and a million points about 9 GB.
- **Convergence:** as for iPSR, we know of no proof. The loop ends after 60 iterations at the latest.

> **Figure 6 (TODO). Where it fails.** A noisy thin wall, a layer which the points fill evenly, and an open surface with the default options.

## 8 Try it, cite it
```bash
pip install git+https://github.com/AminDarabi/repsr
repsr fused points.ply
repsr ipsr points.ply
```

The [guide](https://amindarabi.github.io/repsr/repsr.html) explains all the options. To cite this report:

```bibtex
@misc{darabi2026fused,
  author       = {Amin Darabi},
  title        = {Fused {iPSR}: iterative {Poisson} surface reconstruction
                  for noisy points and outliers},
  howpublished = {Technical report},
  year         = {2026},
  doi          = {TODO},
  url          = {https://amindarabi.github.io/repsr/report.html}
}
```

To cite the program, use "Cite this repository" on [GitHub](https://github.com/AminDarabi/repsr). Please also cite the papers of PSR [1, 2] and iPSR [3].

## References
1. M. Kazhdan, M. Bolitho, H. Hoppe. *Poisson Surface Reconstruction.* Symposium on Geometry Processing, 2006. [doi:10.2312/SGP/SGP06/061-070](https://doi.org/10.2312/SGP/SGP06/061-070)
2. M. Kazhdan, H. Hoppe. *Screened Poisson Surface Reconstruction.* ACM Transactions on Graphics 32(3), 2013. [doi:10.1145/2487228.2487237](https://doi.org/10.1145/2487228.2487237)
3. F. Hou, C. Wang, W. Wang, H. Qin, C. Qian, Y. He. *Iterative Poisson Surface Reconstruction (iPSR) for Unoriented Points.* ACM Transactions on Graphics 41(4), 2022. [doi:10.1145/3528223.3530096](https://doi.org/10.1145/3528223.3530096)
4. M. Kazhdan, A. Klein, K. Dalal, H. Hoppe. *Unconstrained Isosurface Extraction on Arbitrary Octrees.* Symposium on Geometry Processing, 2007. [doi:10.2312/SGP/SGP07/125-133](https://doi.org/10.2312/SGP/SGP07/125-133)
5. S. Katz, A. Tal, R. Basri. *Direct Visibility of Point Sets.* ACM Transactions on Graphics 26(3), 2007. [doi:10.1145/1276377.1276407](https://doi.org/10.1145/1276377.1276407)
6. E. Levina, P. Bickel. *Maximum Likelihood Estimation of Intrinsic Dimension.* Advances in Neural Information Processing Systems 17, 2004. [Paper](https://papers.nips.cc/paper/2004/hash/74934548253bcab8490ebd74afed7031-Abstract.html)
7. M. Berger, J. A. Levine, L. G. Nonato, G. Taubin, C. T. Silva. *A Benchmark for Surface Reconstruction.* ACM Transactions on Graphics 32(2), 2013. [doi:10.1145/2451236.2451246](https://doi.org/10.1145/2451236.2451246)
8. R. Sulzer, R. Marlet, B. Vallet, L. Landrieu. *A Survey and Benchmark of Automatic Surface Reconstruction from Point Clouds.* IEEE Transactions on Pattern Analysis and Machine Intelligence 47(3), 2025. [doi:10.1109/TPAMI.2024.3510932](https://doi.org/10.1109/TPAMI.2024.3510932)
9. P. Guerrero, Y. Kleiman, M. Ovsjanikov, N. J. Mitra. *PCPNet: Learning Local Shape Properties from Raw Point Clouds.* Computer Graphics Forum 37(2), 2018. [doi:10.1111/cgf.13343](https://doi.org/10.1111/cgf.13343)
10. Q.-Y. Zhou, J. Park, V. Koltun. *Open3D: A Modern Library for 3D Data Processing.* 2018. [arXiv:1801.09847](https://arxiv.org/abs/1801.09847)
11. S. Lin, Z. Shi, Y. Liu. *Fast and Globally Consistent Normal Orientation based on the Winding Number Normal Consistency.* ACM Transactions on Graphics 43(6), 2024. [doi:10.1145/3687895](https://doi.org/10.1145/3687895)
12. W. Liu, J. Li, X. Chen, F. Hou, S. Xin, X. Wang, Z. Wu, C. Qian, Y. He. *Diffusing Winding Gradients (DWG): A Parallel and Scalable Method for 3D Reconstruction from Unoriented Point Clouds.* ACM Transactions on Graphics 44(2), 2025. [doi:10.1145/3727873](https://doi.org/10.1145/3727873)
13. D. Xiao, Z. Shi, B. Wang. *Alternately Denoising and Reconstructing Unoriented Point Sets.* Computers & Graphics 116, 2023. [doi:10.1016/j.cag.2023.08.011](https://doi.org/10.1016/j.cag.2023.08.011)
