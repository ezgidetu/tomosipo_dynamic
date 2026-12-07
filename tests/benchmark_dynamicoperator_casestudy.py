"""Times forward and backprojection on 1 to n GPUs, the data behind
docs/dynamicoperator_multigpu_scaling.png. Writes outputs_benchmark_dynop_casestudy/<--csv>.

Usage
    python -B tests/benchmark_dynamicoperator_casestudy.py [--sizes 256,512] [--views 90]
"""
import argparse
import csv
import os
import subprocess
import sys
import threading
import time
from collections import Counter

import astra
import numpy as np
import torch
import tomosipo as ts
import tomosipo_dynamic as tsd

OUTDIR = 'outputs_benchmark_dynop_casestudy'
FIELDS = ['N', 'views', 'T', 'op', 'n', 'wall_s', 'walls', 'paths', 'peak_gpu_mib', 'status']
POOL = 2
NVIDIA_SMI = ['nvidia-smi', '--query-gpu=index,memory.used', '--format=csv,noheader,nounits']


def parse_smi(line):
    index, mib = line.split(',')
    return int(index), float(mib)


class GpuMemoryPoller:
    """Peak used GPU memory in MiB above its value at start, from nvidia-smi,
    so ASTRA's own buffers count too."""

    def __init__(self, gpus):
        self.gpus = gpus
        out = subprocess.run(NVIDIA_SMI, capture_output=True, text=True).stdout
        self.base = dict(parse_smi(line) for line in out.strip().splitlines())
        self.peak = dict(self.base)

    def __enter__(self):
        self.proc = subprocess.Popen(NVIDIA_SMI + ['-lms=50'], stdout=subprocess.PIPE, text=True)
        self.thread = threading.Thread(target=self._poll, daemon=True)
        self.thread.start()
        return self

    def _poll(self):
        for line in self.proc.stdout:
            try:
                gpu, mib = parse_smi(line)
            except ValueError:
                continue
            self.peak[gpu] = max(self.peak.get(gpu, 0.0), mib)

    def __exit__(self, *exc):
        self.proc.terminate()
        self.thread.join(timeout=1.0)

    def peak_above_base(self):
        return max(0.0, max(self.peak[g] - self.base.get(g, 0.0) for g in self.gpus))


def build(N, T, views, devices):
    sg = tsd.scan(num_views=T * views, angular_increment=2 * np.pi / (T * views),
                  is_rotational=True, pg_type="parallel", det_shape=(N, N))
    sg.rebin(bin_size=views)
    tsvg = tsd.time_stacked_volume(num_bins=sg.num_bins, shape=(N, N, N))
    return tsd.dynamicoperator(tsvg, sg, devices=devices)


def make_pool(N, views, adjoint):
    op = build(N, 1, views, [0])._get_operator(0)
    g = torch.Generator().manual_seed(0)
    return [torch.rand(tuple(op.range_shape if adjoint else op.domain_shape), generator=g)
            for _ in range(POOL)]


def free_all(gpus):
    for d in gpus:
        with torch.cuda.device(d):
            torch.cuda.empty_cache()


def discard(t, frame):
    pass


def project(A, adjoint, pool):
    """Project every frame on the operator's GPUs, return how many frames took each path."""
    geom = A.scan_geometry if adjoint else A.time_stacked_volume_geometry
    data = tsd.dynamic_data(geom, frame_fn=lambda t: pool[t % POOL])
    A._project_multi_gpu(data, adjoint=adjoint, callback=discard)
    counts = Counter(path for _, path in A.last_paths.values())
    return ';'.join(f'{path}:{count}' for path, count in sorted(counts.items()))


def measure(A, adjoint, pool, gpus):
    free_all(gpus)
    with GpuMemoryPoller(gpus) as memory:
        t0 = time.perf_counter()
        paths = project(A, adjoint, pool)
        for d in gpus:
            torch.cuda.synchronize(d)
        wall = time.perf_counter() - t0
    return wall, paths, memory.peak_above_base()


def record(table, path, **fields):
    table.append({**dict.fromkeys(FIELDS), 'status': 'ok', **fields})
    with open(path, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(table)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--sizes', default='256,512,1024,1536')
    ap.add_argument('--views', default='18,90,180', help='views per frame')
    ap.add_argument('--frames', default='64')
    ap.add_argument('--large', default='1536', help='sizes run at --large-views only, without warm-up')
    ap.add_argument('--large-views', type=int, default=90)
    ap.add_argument('--reps', type=int, default=2)
    ap.add_argument('--ops', default='fp,bp')
    ap.add_argument('--csv', default='casestudy.csv')
    args = ap.parse_args()
    sizes = [int(v) for v in args.sizes.split(',')]
    large = {int(v) for v in args.large.split(',') if v}
    Ts = [int(t) for t in args.frames.split(',')]
    gpus = list(range(torch.cuda.device_count()))
    os.makedirs(OUTDIR, exist_ok=True)
    csv_path = os.path.join(OUTDIR, args.csv)

    # Create every CUDA context now, so that no timed run pays for it.
    for d in gpus:
        torch.zeros(1, device=f'cuda:{d}')

    versions = (f"tomosipo {ts.__version__}, astra {astra.__version__}, torch {torch.__version__} "
                f"(CUDA {torch.version.cuda}), numpy {np.__version__}, python {sys.version.split()[0]}, "
                f"{len(gpus)}x {torch.cuda.get_device_name(0)}, tomosipo_dynamic from {tsd.__file__}")
    with open(csv_path.replace('.csv', '_versions.txt'), 'w') as f:
        f.write(versions + '\n')
    print(f"{versions}\nsizes {sizes}, T {Ts}\n", flush=True)

    table = []
    for N in sizes:
        views_list = [args.large_views] if N in large else [int(v) for v in args.views.split(',')]
        for views in views_list:
            for op in args.ops.split(','):
                adjoint = op == 'bp'
                pool = make_pool(N, views, adjoint)
                for T in Ts:
                    for n in range(1, len(gpus) + 1):
                        row = dict(N=N, views=views, T=T, op=op, n=n)
                        try:
                            A = build(N, T, views, gpus[:n])
                            # Build every projector before timing.
                            for t in range(T):
                                A._get_operator(t)
                            if N not in large:
                                project(A, adjoint, pool)
                            results = [measure(A, adjoint, pool, gpus[:n]) for _ in range(args.reps)]
                        except Exception as e:
                            oom = isinstance(e, (torch.cuda.OutOfMemoryError, MemoryError))
                            status = 'oom' if oom else f'fail:{type(e).__name__}'
                            record(table, csv_path, **row, status=status)
                            print(f"{N}³ views={views} T={T} {op} n={n}  {status}", flush=True)
                        else:
                            walls = [r[0] for r in results]
                            wall = sum(walls) / len(walls)
                            paths = results[-1][1]
                            peak_gpu = max(r[2] for r in results)
                            record(table, csv_path, **row, wall_s=wall,
                                   walls=';'.join(f'{w:.3f}' for w in walls),
                                   paths=paths, peak_gpu_mib=peak_gpu)
                            print(f"{N}³ views={views} T={T} {op} n={n}  {wall:8.2f} s  "
                                  f"{paths:14s}  GPU {peak_gpu:6.0f} MiB", flush=True)
                        free_all(gpus)
                del pool


if __name__ == "__main__":
    main()
