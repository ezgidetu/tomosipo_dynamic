# tomosipo_dynamic

`tomosipo_dynamic` extends [tomosipo](https://github.com/ahendriksen/tomosipo), the Pythonic wrapper for the ASTRA-Toolbox, from a single static scan to dynamic tomography, where the object changes while it is being measured.

The aim of this library is to:

-   Describe a whole acquisition with one geometry and one operator, instead of a list of per-frame operators
-   Change the temporal resolution of a scan with a single `rebin` call
-   Handle sequences of any length, sequences larger than host memory, and frames larger than GPU memory through one interface, on one GPU or several
-   Work directly on [PyTorch](https://pytorch.org) tensors, on the CPU or the GPU, with `A[t]` usable in tomosipo's `to_autograd`

[tsd_algorithms](https://github.com/ezdetum/tsd_algorithms) is an algorithm development framework built on `tomosipo_dynamic`, the dynamic counterpart of [ts_algorithms](https://github.com/ahendriksen/ts_algorithms). It goes beyond classical reconstruction and covers modern strategies, such as motion compensation, deep image priors, and diffusion models, in one framework.

# Citing

If you use `tomosipo_dynamic` in scientific publications, please cite our paper, currently a preprint:

``` bibtex
@Misc{demircan-tureyen-2026-tomosipodynamic,
  author          = {Demircan-Tureyen, Ezgi and Wang, Xinyuan and Lucka, Felix},
  title           = {{TomosipoDynamic}: A native and unifying algorithm development
                  framework for realistic dynamic {CT} reconstruction},
  year            = 2026,
  note            = {Preprint},
}
```

`tomosipo_dynamic` builds on `tomosipo`, so please also cite [the tomosipo paper](https://doi.org/10.1364/oe.439909):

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

A minimal installation requires a CUDA GPU, Python, PyTorch and NumPy below version 2. Install the ASTRA-Toolbox and tomosipo 0.7.0, which is available as a git tag only, before `tomosipo_dynamic`:

```
pip install astra-toolbox==2.5.0
pip install git+https://github.com/ahendriksen/tomosipo.git@v0.7.0
pip install git+https://github.com/ezdetum/tomosipo_dynamic.git
```

Tested with ASTRA-Toolbox 2.5.0, tomosipo 0.7.0, PyTorch 2.2.0 under CUDA 11.8, NumPy 1.26.4 and Python 3.12. The ASTRA-Toolbox version matters for multi-GPU performance, since earlier releases scale differently on the same hardware.

# Usage

## Forward and backprojection

Forward project and backproject a movie of `T` frames, `b` views per frame, with frames of shape `vol_shape` and a detector of shape `det_shape`. `load_frame(t)` is yours to supply. It returns frame `t`, for instance read from disk.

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
import tomosipo as ts
import torch

dev    = torch.device("cuda")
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

In that loop every transfer blocks, it runs on one GPU, and it cannot handle a frame larger than GPU memory, since the ASTRA-Toolbox only tiles an oversized volume when the data sits on the host. A different temporal binning means rewriting it. In `tomosipo_dynamic` the transfers overlap the projections, more GPUs are the `devices` argument, an oversized frame is tiled on its own, and a new binning is one more `rebin` call. A `callback` takes the place of the memmap, receiving the output frame by frame so the full result is never held in memory at once:

``` python
A.T(Y, callback=lambda t, frame: np.save(f"frame_{t}.npy", frame))
```

## Change the temporal resolution

A `ScanGeometry` holds the whole acquisition as a stream of views, each with its own position in the acquisition and its own acquisition time. `rebin` groups the views into frames, and every call regroups from the acquisition order, so the same scan can be rebinned at any temporal resolution, also after the operator exists.

``` python
# 720 views over eight rotations, 45 views per frame, half a rotation each
sg = tsd.scan(num_views=720, angular_increment=16 * np.pi / 720,
              pg_type="parallel", det_shape=(128, 192))
sg.rebin(bin_size=45)
tsvg = tsd.time_stacked_volume(num_bins=sg.num_bins, shape=(128, 128, 128))
A = tsd.dynamicoperator(tsvg, sg, devices=[0])
print(A.domain_shape)         # (16, 128, 128, 128)
print(A.range_shape)          # (16, 128, 45, 192)

# half the temporal resolution
A.rebin(bin_size=90)
print(A.domain_shape)         # (8, 128, 128, 128)
A.rebin(bin_size=45)
```

`rebin` also takes `num_bins` instead of `bin_size`, `interleaved=True` to deal the views round robin over the frames, and `drop_last=True` to discard trailing views that do not fill a frame. Measurements kept as the raw projection stream, of shape (rows, projections, cols), follow every rebin:

``` python
y = tsd.dynamic_data(sg, views)
A.rebin(bin_size=90)          # y now hands out frames of 90 views
A.rebin(bin_size=45)          # back to 45 views for the example below
```

The operator also accepts such an array directly, as in `A.T(views)`, and groups it by the current bins.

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

## Notes

-   The output type follows the input type. A `DynamicData` gives a `DynamicData`, a torch tensor gives a tensor on the same device, and a NumPy array gives a NumPy array. With `out=`, a preallocated array or tensor is filled in place instead.
-   On a single device, `A(X)` and `A.T(Y)` on a `DynamicData` are lazy. Frames are computed when they are read, for example by `X_rec[t]` or `X_rec.materialize()`. These frames share one buffer, so copy a frame, `X_rec[t].clone()`, if you keep it while reading the next one. On several devices the result is computed during the call and collected in host memory.
-   Results match plain `tomosipo` up to float32 rounding, about 1e-5 relative. `tomosipo_dynamic` passes the geometry to the ASTRA-Toolbox as vectors, while `tomosipo` with angles uses its angle-based projector. Against `tomosipo` geometries converted with `.to_vec()`, the results are bit-identical.

# Performance

The paper measures forward and backprojection of 16 to 64 frames of 256³ to 1536³ voxels, at 18 to 180 views per frame, on one to four NVIDIA GeForce GTX 1080 Ti GPUs with 11 GB each. The frame sizes are chosen so that every memory regime of the operator occurs:

| Frame | Fits on one GPU | Path the operator takes |
|---|---|---|
| 256³, 512³, 1024³ backprojection | twice | double buffered, the transfers of one frame overlap the projection of the next |
| 1024³ forward projection | once | single buffer, transfers and projection in turn |
| 1536³, 13.5 GiB | not at all | tiled by the ASTRA-Toolbox from host memory, within 7.6 GiB of GPU memory |

<img src="docs/dynamicoperator_multigpu_scaling.png" width="800" alt="Speed-up of the forward projection (left) and the backprojection (right) on up to four GPUs over one GPU, one line per frame size">

The figure shows the speed-up over the same pipeline on one GPU, for sequences of 64 frames. Lines are taken at 90 views per frame, and the shaded band spans 18 to 180 views per frame.

| Measurement | Result |
|---|---|
| Forward projection, 4 GPUs over 1 GPU | 2.8 to 3.5× |
| Backprojection, 4 GPUs over 1 GPU | 1.4 to 1.9× |
| Result on 4 GPUs | bitwise identical to 1 GPU |

The backprojection returns a full volume to the host for every frame, so it scales less at every size. Since a frame that exceeds a GPU is tiled on it while whole frames are distributed across GPUs, out-of-core frames and multi-GPU distribution combine through the same call.

[tests/benchmark_dynamicoperator_casestudy.py](tests/benchmark_dynamicoperator_casestudy.py) reproduces the figure. Run without options, it covers the grid of the figure, which takes about 3 hours on four GPUs.

# Acknowledgements

`tomosipo_dynamic` adapts a large portion of its code from [tomosipo](https://github.com/ahendriksen/tomosipo), developed by the Computational Imaging group at CWI. See [NOTICE.txt](NOTICE.txt).
