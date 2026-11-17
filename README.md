# Tomosipo_Dynamic

Tomosipo_Dynamic extends [Tomosipo](https://github.com/ahendriksen/tomosipo), the pythonic wrapper for the ASTRA-toolbox, from a single static scan to dynamic tomography, where the object moves while it is being measured.

The aim of this library is to:

-   Describe a whole acquisition with one geometry and one operator, instead of a list of per-frame operators
    -   The [tsd_algorithms](https://github.com/ezdetum/tsd_algorithms) library contains reconstruction algorithms using Tomosipo_Dynamic
-   Change the temporal resolution of a scan with a single `rebin` call
-   Handle sequences at any scale through one interface
    -   Spread frames across GPUs with one argument
    -   Read frames on demand, so a sequence need not fit in memory
    -   Tile a frame larger than GPU memory
-   Integrate with [PyTorch](https://pytorch.org)

1.  [Citing](#citing)
2.  [Installation](#installation)
3.  [Usage](#usage)
    1.  [The whole task, compared with plain tomosipo](#the-whole-task-compared-with-plain-tomosipo)
    2.  [Create geometries and change the temporal resolution](#create-geometries-and-change-the-temporal-resolution)
    3.  [Express algorithms succinctly](#express-algorithms-succinctly)
    4.  [Work with sequences that do not fit in memory](#work-with-sequences-that-do-not-fit-in-memory)
    5.  [Good to know](#good-to-know)
4.  [Acknowledgements](#acknowledgements)

# Citing

If you use Tomosipo_Dynamic in scientific publications, please cite our paper, currently a preprint:

``` bibtex
@Misc{demircan-tureyen-2026-tomosipodynamic,
  author          = {Demircan-Tureyen, Ezgi and Wang, Xinyuan and Lucka, Felix},
  title           = {{TomosipoDynamic}: A native and unifying algorithm development
                  framework for realistic dynamic {CT} reconstruction},
  year            = 2026,
  note            = {Preprint},
}
```

Tomosipo_Dynamic builds on `tomosipo`, so please also cite [the tomosipo paper](https://doi.org/10.1364/oe.439909):

``` bibtex
@Article{hendriksen-2021-tomos,
  author          = {Hendriksen, Allard and Schut, Dirk and Palenstijn, Willem
                  Jan and Viganò, Nicola and Kim, Jisoo and Pelt, Dani{\"e}l and
                  van Leeuwen, Tristan and Batenburg, K. Joost},
  title           = {Tomosipo: Fast, Flexible, and Convenient {3D} Tomography for
                  Complex Scanning Geometries in {Python}},
  journal         = {Optics Express},
  year            = 2021,
  doi             = {10.1364/oe.439909},
  url             = {https://doi.org/10.1364/oe.439909},
  issn            = {1094-4087},
  month           = {Oct},
  publisher       = {The Optical Society},
}
```

# Installation

A minimal installation requires a CUDA GPU, Python, PyTorch and NumPy below version 2. Tomosipo 0.7.0 is available as a git tag only, so install it first:

```
pip install astra-toolbox==2.5.0
pip install git+https://github.com/ahendriksen/tomosipo.git@v0.7.0
pip install git+https://github.com/ezdetum/tomosipo_dynamic.git
```

Tested with ASTRA-toolbox 2.5.0, tomosipo 0.7.0, PyTorch 2.2.0 under CUDA 11.8, NumPy 1.26.4 and Python 3.12. The ASTRA-toolbox version matters for multi-GPU performance, since earlier releases scale differently on the same hardware.

# Usage

## The whole task, compared with plain tomosipo

Forward project and backproject a movie of `T` frames, `b` views per frame. `load_frame(t)` is yours to supply. It returns frame `t`, for instance read from disk.

``` python
import numpy as np
import tomosipo_dynamic as tsd

# the whole acquisition as one geometry and one operator
sg = tsd.scan(num_views=T * b,
              angular_increment=2*np.pi / (T*b),
              pg_type='parallel',
              det_shape=det_shape)
sg.rebin(b)                   # T frames of b views each
tsvg = tsd.time_stacked_volume(num_bins=T, shape=vol_shape)
A    = tsd.dynamicoperator(tsvg, sg, devices=[0, 1, 2, 3])

# forward project, then reconstruct every frame
X     = tsd.dynamic_data(tsvg, frame_fn=load_frame)
Y     = A(X)                  # X is read one frame at a time
X_rec = A.T(Y)
x     = X_rec.materialize()   # the full (T, *vol_shape) array
```

The same task in plain `tomosipo` needs one operator per frame and a hand-written loop:

``` python
angles = np.linspace(0, 2*np.pi, T*b, endpoint=False)
vg     = ts.volume(shape=vol_shape)
A_list = [ts.operator(vg, ts.parallel(angles=angles[t*b:(t+1)*b],
                                      shape=det_shape))
          for t in range(T)]
for t in range(T):
    x_t = torch.as_tensor(load_frame(t), device="cuda")
    X_rec[t] = A_list[t].T(A_list[t](x_t)).cpu()
```

That loop runs on one GPU, cannot handle a frame larger than GPU memory, and must be rewritten for a different temporal binning. In Tomosipo_Dynamic these are the `devices` argument, automatic tiling of an oversized frame, and one more `rebin` call.

## Create geometries and change the temporal resolution

A `ScanGeometry` holds the whole acquisition as a stream of views, each with its own position and acquisition time. `rebin` groups the views into time frames, and every call regroups from the acquisition order, so the same scan can be rebinned at any resolution.

``` python
import numpy as np
import tomosipo_dynamic as tsd

# 720 views over two rotations, 45 views per frame
sg = tsd.scan(num_views=720, angular_increment=4 * np.pi / 720,
              pg_type="parallel", det_shape=(128, 192))
sg.rebin(bin_size=45)
print(sg.num_bins)            # 16

# One volume per frame, and one operator for the whole sequence
tsvg = tsd.time_stacked_volume(num_bins=sg.num_bins, shape=(128, 128, 128))
A = tsd.dynamicoperator(tsvg, sg, devices=[0])
print(A.domain_shape)         # (16, 128, 128, 128)
print(A.range_shape)          # (16, 128, 45, 192)

# Half the temporal resolution, with no new operator
A.rebin(bin_size=90)
print(A.domain_shape)         # (8, 128, 128, 128)
A.rebin(bin_size=45)
```

`A[t]` is the projection operator of frame `t`, and `A[i:j]` a sub-operator over a range of frames.

## Express algorithms succinctly

The forward projection `A(X)` and the backprojection `A.T(Y)` act on the whole sequence, so SIRT reads as in `tomosipo`, here with a cube that moves between frames.

``` python
import torch

dev = torch.device("cuda")

# A cube that moves along the x axis
X = torch.zeros(A.domain_shape, device=dev)
for t in range(A.num_bins):
    X[t, 50:80, 50:80, 10 + 5 * t:40 + 5 * t] = 1.0
y = A(X)

# Prepare preconditioning matrices R and C
R = 1 / A(torch.ones_like(X)).clamp(min=1e-6)
C = 1 / A.T(torch.ones_like(y)).clamp(min=1e-6)

# Reconstruct all frames, each from its own 45 views
x_rec = torch.zeros_like(X)
for i in range(100):
    x_rec += C * A.T(R * (y - A(x_rec)))
```

Building the operator with `devices=[0, 1, 2, 3]` spreads the frames across those GPUs, with no change to this code.

## Work with sequences that do not fit in memory

A `DynamicData` hands out one frame at a time, and streams through the operator frame by frame, as in [the first example](#the-whole-task-compared-with-plain-tomosipo).

Measurements kept as the raw view stream, of shape (rows, projections, cols), follow every later rebin.

``` python
y = tsd.dynamic_data(sg, views)
A.rebin(bin_size=90)          # y now hands out frames of 90 views
```

A `callback` receives the output frame by frame, so the full result need never be held in memory at once.

``` python
A.T(y, callback=lambda t, frame: np.save(f"frame_{t}.npy", frame))
```

## Good to know

-   The output kind follows the input kind. A `DynamicData` gives a `DynamicData`, a torch tensor gives a tensor on the same device, and a NumPy array gives a NumPy array.
-   On a single device, `A(X)` and `A.T(Y)` on a `DynamicData` are lazy. Frames are computed when they are read, for example by `X_rec[t]` or `X_rec.materialize()`. On several devices the result is computed during the call and collected in host memory.
-   `A.rebin(bin_size=...)` or `A.rebin(num_bins=...)` changes the temporal resolution without building a new operator. `interleaved=True` deals the views round-robin over the frames, and `drop_last=True` discards trailing views that do not fill a frame.
-   Results match plain `tomosipo` up to float32 rounding, about 1e-5 relative. Tomosipo_Dynamic passes the geometry to ASTRA as vectors, while `tomosipo` with angles uses ASTRA's angle-based projector. Against `tomosipo` geometries converted with `.to_vec()`, the results are bit-identical.

# Acknowledgements

Tomosipo_Dynamic adapts a large portion of its code from [tomosipo](https://github.com/ahendriksen/tomosipo), developed by the Computational Imaging group at CWI. See [NOTICE.txt](NOTICE.txt).
