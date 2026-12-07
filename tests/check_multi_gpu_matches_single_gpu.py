"""Checks that projecting on several GPUs gives bitwise the same frames as on one GPU.

Usage
    python tests/check_multi_gpu_matches_single_gpu.py [--devices 0 1 2 3]
"""
import argparse

import numpy as np
import torch
import tomosipo_dynamic as tsd

ok = True


def check(name, cond, info=""):
    global ok
    ok &= bool(cond)
    print(f"  {'OK  ' if cond else 'FAIL'} {name} {info}")


def as_numpy(x):
    if isinstance(x, tsd.DynamicData):
        x = x.materialize()
    if isinstance(x, torch.Tensor):
        x = x.detach().cpu().numpy()
    return np.asarray(x)


ap = argparse.ArgumentParser()
ap.add_argument('--devices', type=int, nargs='+', default=list(range(torch.cuda.device_count())))
ap.add_argument('--frames', type=int, default=8)
ap.add_argument('--views', type=int, default=3, help='views per frame')
ap.add_argument('--vol', type=int, default=64, help='edge of the cubic frame')
ap.add_argument('--det', type=int, default=64, help='edge of the square detector')
args = ap.parse_args()
if len(args.devices) < 2:
    raise SystemExit("Needs at least two GPUs, see --devices.")

T, b = args.frames, args.views
vol_shape, det_shape = (args.vol,) * 3, (args.det,) * 2
print(f"T={T}, {b} views per frame, frame {vol_shape}, detector {det_shape}, devices {args.devices}")

sg = tsd.scan(num_views=T * b, angular_increment=2 * np.pi / (T * b),
              pg_type='parallel', det_shape=det_shape)
sg.rebin(bin_size=b, interleaved=True)
tsvg = tsd.time_stacked_volume(num_bins=sg.num_bins, shape=vol_shape)
A1 = tsd.dynamicoperator(tsvg, sg, devices=args.devices[:1])
An = tsd.dynamicoperator(tsvg, sg, devices=args.devices)

rng = np.random.default_rng(0)
x = rng.random((T, *vol_shape), dtype=np.float32)
y = as_numpy(A1(x))
dev = torch.device(f'cuda:{args.devices[0]}')

inputs = {
    'DynamicData': (lambda: tsd.dynamic_data(tsvg, frame_fn=lambda t: x[t]),
                    lambda: tsd.dynamic_data(sg, frame_fn=lambda t: y[t])),
    'NumPy array': (lambda: x, lambda: y),
    'GPU tensor': (lambda: torch.as_tensor(x, device=dev), lambda: torch.as_tensor(y, device=dev)),
}
for input_type, (make_x, make_y) in inputs.items():
    print(input_type)
    for name, run in (("forward projection", lambda A: A(make_x())),
                      ("backprojection", lambda A: A.T(make_y())),
                      ("A.T(A(x))", lambda A: A.T(A(make_x())))):
        r1, rn = as_numpy(run(A1)), as_numpy(run(An))
        diff = float(np.abs(r1 - rn).max())
        check(f"{name}, {len(args.devices)} GPUs equal 1 GPU", np.array_equal(r1, rn), f"(max abs diff {diff:.1e})")

print("MULTI-GPU MATCHES SINGLE GPU" if ok else "MULTI-GPU DIFFERS FROM SINGLE GPU")
raise SystemExit(0 if ok else 1)
