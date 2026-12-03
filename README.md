# tomosipo_dynamic

Tomosipo_Dynamic extends [Tomosipo](https://github.com/ahendriksen/tomosipo), the pythonic wrapper for the ASTRA-toolbox, from a single static scan to dynamic tomography, where the object moves while it is being measured.

The aim of this library is to:

-   Describe a whole acquisition with one geometry and one operator, instead of a list of per-frame operators
-   Change the temporal resolution of a scan with a single `rebin` call
-   Handle sequences at any scale through one interface, across GPUs, out of memory, and with frames larger than GPU memory
-   Integrate with [PyTorch](https://pytorch.org)

The [tsd_algorithms](https://github.com/ezdetum/tsd_algorithms) library contains reconstruction algorithms using Tomosipo_Dynamic.

1.  [Citing](#citing)
2.  [Installation](#installation)
3.  [Usage](#usage)
    1.  [One geometry, one operator](#one-geometry-one-operator)
    2.  [Change the temporal resolution](#change-the-temporal-resolution)
    3.  [Example: SIRT on a moving object](#example-sirt-on-a-moving-object)
    4.  [Good to know](#good-to-know)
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

## One geometry, one operator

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
A_list = [ts.operator(vg,
                      ts.parallel(angles=angles[t*b:(t+1)*b],
                                  shape=det_shape))
          for t in range(T)]

X_rec = np.lib.format.open_memmap(
    "X_rec.npy", mode="w+",
    dtype=np.float32,
    shape=(T, *vol_shape))
for t in range(T):
    x_t = torch.as_tensor(load_frame(t),
                          device=dev)
    y_t = A_list[t](x_t)
    X_rec[t] = A_list[t].T(y_t).cpu()
    del x_t, y_t
```

That loop runs on one GPU, cannot handle a frame larger than GPU memory, and must be rewritten for a different temporal binning. In Tomosipo_Dynamic these are the `devices` argument, automatic tiling of an oversized frame, and one more `rebin` call. A `callback` takes the place of the memmap, receiving the output frame by frame so the full result is never held in memory at once:

``` python
A.T(Y, callback=lambda t, frame: np.save(f"frame_{t}.npy", frame))
```

## Change the temporal resolution

A `ScanGeometry` holds the whole acquisition as a stream of views, each with its own position and acquisition time. `rebin` groups the views into frames, and every call regroups from the acquisition order, so the same scan can be rebinned at any resolution, also after the operator exists.

``` python
# 720 views over eight rotations, 45 views per frame, half a rotation each
sg = tsd.scan(num_views=720, angular_increment=16 * np.pi / 720,
              pg_type="parallel", det_shape=(128, 192))
sg.rebin(bin_size=45)
tsvg = tsd.time_stacked_volume(num_bins=sg.num_bins, shape=(128, 128, 128))
A = tsd.dynamicoperator(tsvg, sg, devices=[0])
print(A.domain_shape)         # (16, 128, 128, 128)
print(A.range_shape)          # (16, 128, 45, 192)

# half the temporal resolution, with no new operator
A.rebin(bin_size=90)
print(A.domain_shape)         # (8, 128, 128, 128)
A.rebin(bin_size=45)
```

`rebin` also takes `num_bins` instead of `bin_size`, `interleaved=True` to deal the views round-robin over the frames, and `drop_last=True` to discard trailing views that do not fill a frame. Measurements kept as the raw view stream, of shape (rows, projections, cols), follow every rebin:

``` python
y = tsd.dynamic_data(sg, views)
A.rebin(bin_size=90)          # y now hands out frames of 90 views
```

`A[t]` is the projection operator of frame `t`, and `A[i:j]` a sub-operator over a range of frames.

## Example: SIRT on a moving object

`A(X)` and `A.T(Y)` act on the whole sequence, so SIRT is written exactly as for a static scan. Here, with the 16-frame operator from above, a cube moves along the x axis:

``` python
import torch

dev = torch.device("cuda")

X = torch.zeros(A.domain_shape, device=dev)
for t in range(A.num_bins):
    X[t, 50:80, 50:80, 10 + 5 * t:40 + 5 * t] = 1.0
y = A(X)

R = 1 / A(torch.ones_like(X)).clamp(min=1e-6)
C = 1 / A.T(torch.ones_like(y)).clamp(min=1e-6)

x_rec = torch.zeros_like(X)
for i in range(100):
    x_rec += C * A.T(R * (y - A(x_rec)))
```

Each frame is reconstructed from its own 45 views. Building the operator with `devices=[0, 1, 2, 3]` spreads the frames across those GPUs, with no change to this code. This pays off for large frames, while a small problem like this one runs faster on a single GPU.

## Good to know

-   The output kind follows the input kind. A `DynamicData` gives a `DynamicData`, a torch tensor gives a tensor on the same device, and a NumPy array gives a NumPy array.
-   On a single device, `A(X)` and `A.T(Y)` on a `DynamicData` are lazy. Frames are computed when they are read, for example by `X_rec[t]` or `X_rec.materialize()`. On several devices the result is computed during the call and collected in host memory.
-   Results match plain `tomosipo` up to float32 rounding, about 1e-5 relative. Tomosipo_Dynamic passes the geometry to ASTRA as vectors, while `tomosipo` with angles uses ASTRA's angle-based projector. Against `tomosipo` geometries converted with `.to_vec()`, the results are bit-identical.

# Acknowledgements

Tomosipo_Dynamic adapts a large portion of its code from [tomosipo](https://github.com/ahendriksen/tomosipo), developed by the Computational Imaging group at CWI. See [NOTICE.txt](NOTICE.txt).
