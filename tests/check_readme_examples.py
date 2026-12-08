"""Runs the README examples and checks what they claim.

Usage
    python tests/check_readme_examples.py
"""
import os
import tempfile
import time

import numpy as np
import torch
import tomosipo as ts
import tomosipo_dynamic as tsd

ok = True
gpus = list(range(min(4, torch.cuda.device_count())))


def check(name, cond, info=""):
    global ok
    ok &= bool(cond)
    print(f"  {'OK  ' if cond else 'FAIL'} {name} {info}")


def rel(a, b):
    a, b = torch.as_tensor(np.asarray(a)), torch.as_tensor(np.asarray(b))
    return float((a - b).abs().max() / b.abs().max())


print("Forward and backprojection")
T, b = 8, 10
vol_shape, det_shape = (64, 64, 64), (64, 96)
rng = np.random.default_rng(0)
movie = rng.random((T, *vol_shape), dtype=np.float32)
load_frame = lambda t: movie[t]

sg = tsd.scan(num_views=T * b,
              angular_increment=2*np.pi / (T*b),
              pg_type='parallel',
              det_shape=det_shape)
sg.rebin(b)
tsvg = tsd.time_stacked_volume(num_bins=T, shape=vol_shape)
A = tsd.dynamicoperator(tsvg, sg, devices=gpus)
X = tsd.dynamic_data(tsvg, frame_fn=load_frame)
Y = A(X)
X_rec = A.T(Y)
x = X_rec.materialize()
check("materialize gives the full (T, *vol_shape) array", tuple(x.shape) == (T, *vol_shape), tuple(x.shape))

print("Change the temporal resolution")
# 720 views over eight rotations, 45 views per frame, half a rotation each
sg = tsd.scan(num_views=720, angular_increment=16 * np.pi / 720,
              pg_type="parallel", det_shape=(128, 192))
sg.rebin(bin_size=45)
tsvg = tsd.time_stacked_volume(num_bins=sg.num_bins, shape=(128, 128, 128))
A = tsd.dynamicoperator(tsvg, sg, devices=[0])
check("domain_shape", A.domain_shape == (16, 128, 128, 128), A.domain_shape)
check("range_shape", A.range_shape == (16, 128, 45, 192), A.range_shape)
A.rebin(bin_size=90)
check("domain_shape after rebin(90)", A.domain_shape == (8, 128, 128, 128), A.domain_shape)
A.rebin(bin_size=45)
check("domain_shape after rebin(45)", A.domain_shape == (16, 128, 128, 128), A.domain_shape)

dev = torch.device("cuda")
cube = torch.zeros(A.domain_shape, device=dev)
for t in range(A.num_bins):
    cube[t, 50:80, 50:80, 10 + 5 * t:40 + 5 * t] = 1.0
y_frames = A(cube).cpu().numpy()
views = np.ascontiguousarray(y_frames.transpose(1, 0, 2, 3).reshape(128, 720, 192))

y = tsd.dynamic_data(sg, views)
A.rebin(bin_size=90)
f0 = np.asarray(y[0])
check("raw projection stream: frame shape after rebin(90)", f0.shape == (128, 90, 192), f0.shape)
check("raw projection stream: frame 0 holds views 0..89", np.array_equal(f0, views[:, :90]))
A.rebin(bin_size=45)
check("A.T(views) groups the raw stream by the current bins", np.array_equal(A.T(views), A.T(y_frames)))

print("Example: SIRT on a moving object")
for devices in ([0], gpus):
    A = tsd.dynamicoperator(tsvg, sg, devices=devices)
    t0 = time.perf_counter()

    X = cube.clone()
    y = A(X)

    R = 1 / A(torch.ones_like(X)).clamp(min=1e-6)
    C = 1 / A.T(torch.ones_like(y)).clamp(min=1e-6)

    x_rec = torch.zeros_like(X)
    res = []
    for i in range(100):
        x_rec += C * A.T(R * (y - A(x_rec)))
        if i in (0, 99):
            res.append(float(torch.linalg.norm(y - A(x_rec)) / torch.linalg.norm(y)))

    err = float(torch.linalg.norm(x_rec - X) / torch.linalg.norm(X))
    print(f"  devices={devices}: {time.perf_counter() - t0:.1f} s, "
          f"data residual {res[0]:.3f} -> {res[1]:.3f}, rel. error to the cube {err:.3f}")
    check("output is a tensor on the input device", isinstance(x_rec, torch.Tensor) and x_rec.device == X.device)
    check("residual decreases", res[1] < res[0])
    check("cube is recovered", err < 0.5, f"(rel. error {err:.3f})")
    if len(devices) == 1:
        x_single = x_rec.clone()
    else:
        d = float(torch.linalg.norm(x_rec - x_single) / torch.linalg.norm(x_single))
        check(f"{len(devices)} GPUs match 1 GPU", d < 1e-4, f"({d:.1e})")
print("  the timings above show whether one GPU is faster for this small problem")

print("Notes")
A = tsd.dynamicoperator(tsvg, sg, devices=[0])
y = tsd.dynamic_data(sg, views)
tmp = tempfile.mkdtemp()
res = A.T(y, callback=lambda t, frame: np.save(os.path.join(tmp, f"frame_{t}.npy"), frame))
files = sorted(os.listdir(tmp))
check("callback: nothing is returned", res is None)
check("callback: one file per frame", len(files) == A.num_bins, f"{len(files)} files")
check("callback: frame shape", np.load(os.path.join(tmp, files[0])).shape == (128, 128, 128))
x_np = cube.cpu().numpy()
check("NumPy array in, NumPy array out", isinstance(A(x_np), np.ndarray))
check("tensor in, tensor on the same device out", A(cube).device == cube.device)
lazy = A(tsd.dynamic_data(tsvg, frame_fn=lambda t: x_np[t]))
check("DynamicData in, DynamicData out", isinstance(lazy, tsd.DynamicData))
out = np.zeros(A.range_shape, dtype=np.float32)
check("out= is filled in place", A(x_np, out=out) is out and np.array_equal(out, A(x_np)))
f_a = lazy[0]
f_b = lazy[1]
check("lazy frames on one device share one buffer", f_a.data_ptr() == f_b.data_ptr())

angles = np.linspace(0, 2*np.pi, T*b, endpoint=False)
vg = ts.volume(shape=vol_shape)
pgs = [ts.parallel(angles=angles[t*b:(t+1)*b], shape=det_shape) for t in range(T)]
for name, geoms in (("angles", pgs), ("to_vec()", [pg.to_vec() for pg in pgs])):
    A_list = [ts.operator(vg, pg) for pg in geoms]
    x_ts = np.stack([A_list[t].T(A_list[t](load_frame(t))) for t in range(T)])
    d = rel(x, x_ts)
    if name == "angles":
        check("matches plain tomosipo up to float32 rounding", d < 1e-4, f"(max rel. diff {d:.1e})")
    else:
        check("bit-identical to plain tomosipo with to_vec()", d == 0.0, f"(max rel. diff {d:.1e})")

print("ALL README EXAMPLES OK" if ok else "SOME README EXAMPLES FAILED")
raise SystemExit(0 if ok else 1)
