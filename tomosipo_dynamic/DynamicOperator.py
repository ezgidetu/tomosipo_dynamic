import torch
import astra
import tomosipo
import tomosipo.torch_support  # noqa: F401 — enables torch tensors through tomosipo ops
import numpy as np
import tomosipo_dynamic as tsd
from tomosipo.astra import direct_fp, direct_bp
from tomosipo.Data import Data
from tomosipo_dynamic.DynamicData import DynamicData, is_dynamic_data
from typing import Union


def _to_link(dynamic_geometry, x):
    if isinstance(x, Data):
        return x.link
    else:
        return tsd.dynamic_link(dynamic_geometry, x)


def dynamicoperator(time_stacked_volume_geometry,
                    scan_geometry,
                    voxel_supersampling=1,
                    detector_supersampling=1,
                    additive=False,
                    devices=None):
    """
    Create dynamic tomographic operator as a block of tomographic operators.

    The output kind of ``A(X)`` / ``A.T(Y)`` follows the input kind and the
    explicit ``out``/``callback`` arguments; the device count only changes the
    schedule, never the return type: a torch tensor or numpy array comes back
    as the same kind on the input's device, a DynamicData input yields a
    DynamicData output, ``callback=fn`` pushes host frames via ``fn(t, frame)``
    and returns None, and a provided ``out`` buffer is filled and returned.

    devices: int, list of ints, or None.
        Which CUDA device(s) to use.  None or a single int → single-GPU (frames
        that fit run zero-copy; a host-resident frame larger than the GPU streams
        out of core via ASTRA tiling).  A list of ints → standalone inter-frame
        multi-GPU: whole frames are distributed across the GPUs, one worker
        thread per device (see ``stream``).  The list is also read as metadata by
        the frame-parallel engine in ``tsd_algorithms``.
    additive: bool.
        If True, results are accumulated into a caller-provided ``out`` buffer
        instead of overwriting it.  Wherever no such buffer exists (fresh
        allocation, streaming output, multi-GPU collection) the result equals
        the non-additive result.
    """
    if time_stacked_volume_geometry.num_bins != scan_geometry.num_bins:
        raise ValueError("Volume geometry num_bins does not match scan geometry num_bins.")
    return DynamicOperator(
        time_stacked_volume_geometry=time_stacked_volume_geometry,
        scan_geometry=scan_geometry,
        voxel_supersampling=voxel_supersampling,
        detector_supersampling=detector_supersampling,
        additive=additive,
        devices=devices,
    )


class DynamicOperator:
    """
    A matrix-free dynamic tomography projection operator.

    With ``devices=[d0, d1, ...]`` it parallelises a whole movie across GPUs
    itself, one worker thread per device, distributing whole frames (see
    ``stream``).  Threads are correct here because each frame is just an ASTRA
    FP/BP, which releases the GIL and is thread-safe on 2.5, and the GPU is
    chosen by the data (zero-copy GPULink follows the tensor's device) rather
    than the process-global ``set_gpu_index``.  With a single device it runs
    sequentially, so it is also safe inside a worker of ``tsd_algorithms``.
    """

    def __init__(self, time_stacked_volume_geometry, scan_geometry,
                 voxel_supersampling=1, detector_supersampling=1, additive=False,
                 devices=None):
        super(DynamicOperator, self).__init__()
        self.time_stacked_volume_geometry = time_stacked_volume_geometry
        self.scan_geometry = scan_geometry
        self.voxel_supersampling = voxel_supersampling
        self.detector_supersampling = detector_supersampling
        self.additive = additive
        self.astra_compat_operators = {}

        # Normalise device list
        if devices is None:
            self._devices = [0]
        elif isinstance(devices, int):
            self._devices = [devices]
        else:
            self._devices = list(devices)

        self._device = torch.device(f'cuda:{self._devices[0]}')

        # Which device owns each frame.  None means round robin over the
        # devices, the right pattern when the operator is used on its own:
        # projecting a sequence treats every frame independently.  A solver
        # whose maps couple neighbouring frames replaces it through
        # assign_frames, so that every reader of device_for sees one map.
        self._frame_device = None

        self._transpose = DynamicBackprojectionOperator(self)

    def get_init_args(self):
        """Return picklable kwargs for reconstructing this operator in a worker process.

        Workers call ``dynamicoperator(**A.get_init_args(), devices=[device_id])``
        to create an equivalent single-GPU operator in their own CUDA context.
        All returned values are pure Python / numpy — safe to pickle with spawn.
        """
        return {
            'time_stacked_volume_geometry': self.time_stacked_volume_geometry,
            'scan_geometry': self.scan_geometry,
            'voxel_supersampling': self.voxel_supersampling,
            'detector_supersampling': self.detector_supersampling,
            'additive': self.additive,
        }

    def rebin(self, bin_size=None, *, num_bins=None, interleaved=False, drop_last=False):
        """Rebin the underlying scan geometry in place and keep the operator consistent.

        Forwards to ``ScanGeometry.rebin`` (same signature), matches the volume
        geometry's bin count to the new binning, and drops the cached per-frame
        ASTRA projectors, which were built for the old angle grouping.

        Note: the range shape changes with the binning, so projection data made
        under the old binning must be regrouped accordingly by the caller.
        """
        self.scan_geometry.rebin(bin_size, num_bins=num_bins, interleaved=interleaved,
                                 drop_last=drop_last)
        self.time_stacked_volume_geometry.rebin(self.scan_geometry.num_bins)
        self.astra_compat_operators = {}
        self._frame_device = None      # sized for the old frame count

    def _create_single_operator(self, i):
        """Create the ASTRA projector for frame index i."""
        return tomosipo.operator(
            self.time_stacked_volume_geometry[i],
            self.scan_geometry[i],
            self.voxel_supersampling,
            self.detector_supersampling,
            self.additive,
        )

    def _get_operator(self, i):
        """Return the projector for frame i, creating it lazily if needed.

        Lazy creation is not thread-safe (dict insertion races), so the multi-GPU
        ``stream`` pre-creates every frame's projector up front; worker threads
        then only read this dict.
        """
        if i not in self.astra_compat_operators:
            dev_id = self._device_id(i)
            with torch.cuda.device(dev_id):
                self.astra_compat_operators[i] = self._create_single_operator(i)
        return self.astra_compat_operators[i]

    def _fp(self, volume, out=None, callback=None):
        return self._apply(volume, adjoint=False, out=out, callback=callback)

    def _bp(self, projection, out=None, callback=None):
        return self._apply(projection, adjoint=True, out=out, callback=callback)

    def _apply(self, data, adjoint, out=None, callback=None):
        """Kind-stable dispatch: the output kind follows the input kind and the
        explicit out/callback arguments; the device count only changes scheduling.

          callback given  -> None (host frames pushed to callback(t, frame))
          out given       -> out, filled
          DynamicData in  -> DynamicData out
          tensor/array in -> same kind out, on the input's device
        """
        if callback is not None and out is not None:
            raise ValueError("Pass either 'callback' or 'out', not both.")
        out_geom = self.time_stacked_volume_geometry if adjoint else self.scan_geometry

        if len(self._devices) > 1:
            res = self.stream(data, adjoint=adjoint, out=out, callback=callback)
            if callback is not None or out is not None:
                return res            # None, or the filled out buffer
            # deliver in the input's kind (stream collects a host tensor)
            if is_dynamic_data(data):
                return tsd.dynamic_data(out_geom, frame_fn=lambda t: res[t])
            if isinstance(data, np.ndarray):
                return res.numpy()
            if isinstance(data, torch.Tensor) and data.is_cuda:
                return res.to(data.device)
            return res

        # --- single-GPU ---
        if callback is not None:
            frame_fn = self._single_gpu_frames(data, adjoint)
            for t in range(self.num_bins):
                callback(t, frame_fn(t).detach().cpu())
            return None

        if is_dynamic_data(data):
            frame_fn = self._single_gpu_frames(data, adjoint)
            if out is not None:
                for t in range(self.num_bins):
                    fr = frame_fn(t)
                    if isinstance(out, torch.Tensor):
                        out[t].copy_(fr)
                    else:
                        out[t] = fr.detach().cpu().numpy()
                return out
            return tsd.dynamic_data(out_geom, frame_fn=frame_fn)

        return self._bp_materialized(data, out) if adjoint else self._fp_materialized(data, out)

    def _single_gpu_frames(self, data, adjoint):
        """Return a frame_fn producing per-frame results on this operator's
        device, for a materialized or DynamicData input.  The result buffer is
        reused between frames, so callers must copy before the next call if
        they need to retain a frame."""
        dev = self._device
        op0 = self._get_operator(0)
        in_shape  = tuple(op0.range_shape  if adjoint else op0.domain_shape)
        out_shape = tuple(op0.domain_shape if adjoint else op0.range_shape)

        dyn = is_dynamic_data(data)
        if not dyn:
            data = self._coerce_range_shape(data) if adjoint else self._coerce_domain_shape(data)

        staged  = None
        out_buf = torch.empty(out_shape, device=dev, dtype=torch.float32)

        def frame_fn(i):
            nonlocal staged
            f = data.frame_at(i) if dyn else data[i]
            if not (isinstance(f, torch.Tensor) and f.is_cuda):
                if staged is None:
                    staged = torch.empty(in_shape, device=dev, dtype=torch.float32)
                staged.copy_(f if isinstance(f, torch.Tensor)
                             else torch.as_tensor(np.array(f), dtype=torch.float32))
                f = staged
            elif not f.is_contiguous():
                f = f.contiguous()
            if self.additive:
                out_buf.zero_()   # per-frame ops add; don't accumulate across frames
            op = self._get_operator(i)
            if adjoint:
                op._bp(f, out_buf)
            else:
                op._fp(f, out_buf)
            return out_buf

        return frame_fn

    def _fp_materialized(self, volume, out=None):
        volume = self._coerce_domain_shape(volume)
        tsvlink = _to_link(self.time_stacked_volume_geometry, volume)

        if out is not None:
            slink = _to_link(self.scan_geometry, out)
        else:
            slink = tsvlink.new_empty(self.range_shape, self.num_bins)
            if self.additive:
                slink.data[:] = 0   # new_empty is uninitialized; add into zeros

        vlinks = []
        plinks = []
        for i in range(self.num_bins):
            xi_view = tsvlink.data[i, ...]
            yi_view = slink.data[i, ...]
            if isinstance(xi_view, torch.Tensor) and not xi_view.is_contiguous():
                xi_view = xi_view.contiguous()
            vlinks.append(tomosipo.link(self.time_stacked_volume_geometry[i], xi_view))
            plinks.append(tomosipo.link(self.scan_geometry[i], yi_view))

        for i in range(self.num_bins):
            direct_fp(self._get_operator(i).astra_projector, vlinks[i], plinks[i], additive=self.additive)

        return slink.data

    def _bp_materialized(self, projection, out=None):
        projection = self._coerce_range_shape(projection)
        slink = _to_link(self.scan_geometry, projection)

        if out is not None:
            tsvlink = _to_link(self.time_stacked_volume_geometry, out)
        else:
            tsvlink = slink.new_empty(self.domain_shape, self.num_bins)
            if self.additive:
                tsvlink.data[:] = 0   # new_empty is uninitialized; add into zeros

        vlinks = []
        plinks = []
        for i in range(self.num_bins):
            yi = slink.data[i, ...]
            xi = tsvlink.data[i, ...]
            if isinstance(yi, torch.Tensor) and not yi.is_contiguous():
                yi = yi.contiguous()
            if isinstance(xi, torch.Tensor) and not xi.is_contiguous():
                xi = xi.contiguous()
            plinks.append(tomosipo.link(self.scan_geometry[i], yi))
            vlinks.append(tomosipo.link(self.time_stacked_volume_geometry[i], xi))

        for i in range(self.num_bins):
            direct_bp(self._get_operator(i).astra_projector, vlinks[i], plinks[i], additive=self.additive)

        return tsvlink.data

    # ------------------------------------------------------------------
    # Standalone multi-GPU engine (devices=[list]).  A whole movie is distributed
    # over the GPUs by one persistent worker THREAD per device, pulling frame
    # indices from a shared queue (automatic load balancing).  Threads — not
    # processes — because each frame is just an ASTRA FP/BP, which releases the
    # GIL and is thread-safe on 2.5, and the GPU is chosen by the data (zero-copy
    # GPULink follows the tensor's device) instead of the process-global
    # set_gpu_index.  So no IPC, no shared-memory ring, no pickling: threads share
    # the input directly and write results straight into one output tensor.
    #
    # Bounded memory: only one frame per GPU is in flight at a time (each thread
    # reuses its own input/output buffers), and an over-sized OUTPUT movie can be
    # consumed frame-by-frame via ``callback`` without ever holding the whole result.
    # A frame too big for its GPU falls back to ASTRA out-of-core tiling on that
    # GPU (serialised under a lock, since host-managed tiling picks its GPU from
    # set_gpu_index, which is process-global).
    #
    # (ASTRA-native intra-frame volume splitting is NOT used: it replicates the
    # whole volume on every device, so it neither saves memory nor fits an
    # over-sized frame, and is slower than out-of-core tiling.)
    # ------------------------------------------------------------------

    def stream(self, data, adjoint=False, callback=None, out=None):
        """Project a whole movie across GPUs, one worker thread per device.

        ``data`` is a materialized tensor or a streaming DynamicData.  If
        ``callback`` is given it is called ``callback(t, frame)`` per output
        frame (a host tensor) and nothing is returned, so an over-sized movie's
        output need not be held; otherwise the full result is collected and
        returned as a host tensor.
        """
        import threading
        import queue as _queue

        if callback is not None and out is not None:
            raise ValueError("Pass either 'callback' or 'out', not both.")

        T = self.num_bins
        devices = self._devices

        # Pre-create every frame's projector here — lazy creation in the workers
        # would race the dict — so the threads below only read it.
        for t in range(T):
            self._get_operator(t)

        per = self._get_operator(0)
        out_shape = tuple(per.domain_shape if adjoint else per.range_shape)
        in_shape  = tuple(per.range_shape  if adjoint else per.domain_shape)

        # Frame source: a tensor (GPU or host) or a streaming DynamicData.  Coerce
        # a materialized input to (T, *frame) once, then index per frame.
        dyn = is_dynamic_data(data)
        if not dyn:
            data = self._coerce_range_shape(data) if adjoint else self._coerce_domain_shape(data)

        def frame_of(t):
            fr = data.frame_at(t) if dyn else data[t]
            if not isinstance(fr, torch.Tensor):
                fr = torch.as_tensor(np.asarray(fr, dtype=np.float32))
            return fr

        result = None
        callback_lock = threading.Lock()
        if callback is None:
            result = torch.empty((T,) + out_shape, dtype=torch.float32)

            def callback(t, fr):
                result[t] = fr

        q = _queue.Queue()
        for t in range(T):
            q.put(t)
        errors = []
        astra_reg_lock = threading.Lock()   # guards ASTRA's object registry (create/get/delete)

        def worker(dev_id):
            # Per-GPU pipeline with pinned host staging and a separate copy stream.
            # Buffering ADAPTS to frame size:
            #   depth 2 -> double buffer: frame N+1's H2D overlaps frame N's compute,
            #              and frame N's D2H overlaps frame N+1's compute (op._fp/_bp
            #              block until done, so out_g is ready on return).  Both
            #              transfers hide behind ASTRA compute.
            #   depth 1 -> single buffer: GPU-resident but serial (no overlap); used
            #              when 2x a frame won't fit.  Still parallel across GPUs.
            #   depth 0 -> frame doesn't fit at all: ASTRA tiles it out of core
            #              (serialised via the set_gpu_index lock).
            # A frame that OOMs the GPULink compute also falls back to tiling.
            dev = torch.device(f'cuda:{dev_id}')
            cp = torch.cuda.Stream(device=dev)

            depth = 2
            in_g = out_g = None
            while depth >= 1:                                 # shrink until the buffers fit
                try:
                    in_g  = [torch.empty(in_shape,  device=dev, dtype=torch.float32) for _ in range(depth)]
                    out_g = [torch.empty(out_shape, device=dev, dtype=torch.float32) for _ in range(depth)]
                    break
                except torch.cuda.OutOfMemoryError:
                    in_g = out_g = None
                    torch.cuda.empty_cache()
                    depth -= 1
            if depth >= 1:
                try:
                    in_h  = [torch.empty(in_shape,  dtype=torch.float32, pin_memory=True) for _ in range(depth)]
                    out_h = [torch.empty(out_shape, dtype=torch.float32, pin_memory=True) for _ in range(depth)]
                except Exception:                             # pinned alloc may fail -> pageable
                    in_h  = [torch.empty(in_shape,  dtype=torch.float32) for _ in range(depth)]
                    out_h = [torch.empty(out_shape, dtype=torch.float32) for _ in range(depth)]
                e_in  = [torch.cuda.Event() for _ in range(depth)]
                e_out = [torch.cuda.Event() for _ in range(depth)]

            def pull():
                try:
                    return q.get_nowait()
                except _queue.Empty:
                    return None

            def tiled(t):
                # Over-sized frame: host-managed data3d, ASTRA tiles it in z-slabs.
                # The GPU is pinned per-ALGORITHM via cfg['option']['GPUindex'] (thread-
                # safe) instead of the process-global set_gpu_index, so frames on
                # different GPUs tile in PARALLEL.  Only ASTRA's object registry
                # (create/get/delete) is serialised; the tiling run() is concurrent.
                op = self._get_operator(t)
                vg_astra = op.astra_compat_vg.to_astra()
                pg_astra = op.astra_compat_pg.to_astra()
                in_host = frame_of(t).detach().to('cpu').numpy().astype(np.float32, copy=False)
                with astra_reg_lock:
                    if adjoint:
                        sid = astra.data3d.create('-proj3d', pg_astra, in_host)
                        vid = astra.data3d.create('-vol', vg_astra, 0)
                        cfg = astra.astra_dict('BP3D_CUDA')
                        cfg['ProjectionDataId'] = sid
                        cfg['ReconstructionDataId'] = vid
                        out_id = vid
                    else:
                        vid = astra.data3d.create('-vol', vg_astra, in_host)
                        sid = astra.data3d.create('-proj3d', pg_astra, 0)
                        cfg = astra.astra_dict('FP3D_CUDA')
                        cfg['VolumeDataId'] = vid
                        cfg['ProjectionDataId'] = sid
                        out_id = sid
                    # Kernel settings (supersampling) come from the frame's
                    # projector so tiled results match the in-core path —
                    # FP3D_CUDA/BP3D_CUDA silently ignore supersampling passed
                    # as algorithm options (probed on 2.5.0).  The per-algorithm
                    # GPUindex option overrides the projector's device, keeping
                    # the thread-safe pinning.
                    cfg['ProjectorId'] = op.astra_projector
                    cfg['option'] = {'GPUindex': dev_id}
                    alg = astra.algorithm.create(cfg)
                astra.algorithm.run(alg)                      # the tiling — runs in parallel
                with astra_reg_lock:
                    out_host = astra.data3d.get(out_id).copy()
                    astra.algorithm.delete(alg)
                    astra.data3d.delete(vid)
                    astra.data3d.delete(sid)
                return torch.from_numpy(out_host)

            def emit_tiled(t):
                fr = tiled(t)                                 # OOC compute OUTSIDE the lock
                with callback_lock:                           # so frames tile in parallel
                    callback(t, fr)

            # depth 0: nothing fits — pure out-of-core.
            if depth == 0:
                cur = pull()
                while cur is not None:
                    try:
                        emit_tiled(cur)
                    except Exception as e:
                        errors.append(f"multi-GPU thread (frame {cur}): {type(e).__name__}: {e}")
                        torch.cuda.empty_cache(); return
                    cur = pull()
                return

            def prefetch(b, t):
                in_h[b].copy_(frame_of(t))                    # host -> pinned
                with torch.cuda.stream(cp):
                    in_g[b].copy_(in_h[b], non_blocking=True)  # async H2D
                e_in[b].record(cp)

            def drain(frame, b):                              # deliver one finished frame
                e_out[b].synchronize()                        # its D2H has landed
                fr = out_h[b].clone()                         # host memcpy OUTSIDE the lock
                with callback_lock:                           # so output gathers in parallel
                    callback(frame, fr)

            def compute(b, t):                                # GPULink FP/BP into out_g[b]
                op = self._get_operator(t)
                if self.additive:
                    out_g[b].zero_()   # per-frame ops add; don't accumulate across frames
                if adjoint:
                    op._bp(in_g[b], out_g[b])
                else:
                    op._fp(in_g[b], out_g[b])                 # blocks -> out_g[b] ready

            # depth 1: GPU-resident but serial (a frame fits once, not twice).
            if depth == 1:
                tiling = False
                cur = pull()
                while cur is not None:
                    try:
                        if tiling:
                            emit_tiled(cur); cur = pull(); continue
                        try:
                            prefetch(0, cur)
                            e_in[0].synchronize()
                            compute(0, cur)
                            with torch.cuda.stream(cp):
                                out_h[0].copy_(out_g[0], non_blocking=True)
                            e_out[0].record(cp)
                            drain(cur, 0)
                        except torch.cuda.OutOfMemoryError:
                            torch.cuda.empty_cache(); tiling = True
                            emit_tiled(cur)
                        cur = pull()
                    except Exception as e:
                        errors.append(f"multi-GPU thread (frame {cur}): {type(e).__name__}: {e}")
                        torch.cuda.empty_cache(); return
                return

            # depth 2: full pipeline (H2D and D2H both overlap compute).
            tiling = False
            cur = pull()
            if cur is not None:
                prefetch(0, cur)                              # prime the pipeline
            b = 0
            prev = None                                       # (frame, buf) with D2H in flight
            while cur is not None:
                try:
                    if tiling:                                # sticky out-of-core path
                        if prev is not None:
                            drain(*prev); prev = None
                        emit_tiled(cur)
                        cur = pull()
                        continue

                    nxt = pull()
                    nb = 1 - b
                    if nxt is not None:
                        prefetch(nb, nxt)                     # H2D(nxt) overlaps compute(cur)

                    e_in[b].synchronize()                     # cur's input has landed
                    try:
                        compute(b, cur)
                    except torch.cuda.OutOfMemoryError:
                        torch.cuda.empty_cache()
                        if prev is not None:
                            drain(*prev); prev = None
                        tiling = True                         # cur (and the rest) too big -> tile
                        emit_tiled(cur)
                        cur, b = nxt, nb
                        continue
                    with torch.cuda.stream(cp):               # async D2H(cur), overlaps next compute
                        out_h[b].copy_(out_g[b], non_blocking=True)
                    e_out[b].record(cp)
                    if prev is not None:                      # deliver the frame one step behind
                        drain(*prev)
                    prev = (cur, b)
                    cur, b = nxt, nb
                except Exception as e:
                    errors.append(f"multi-GPU thread (frame {cur}): {type(e).__name__}: {e}")
                    torch.cuda.empty_cache()
                    return
            if prev is not None:                              # drain the final frame
                drain(*prev)

        # One thread per *physical* GPU: each device is driven by exactly one
        # thread (frames pulled sequentially), so there is no concurrent same-GPU
        # ASTRA access.  Duplicate device ids collapse to a single thread.
        unique_devices = list(dict.fromkeys(devices))
        threads = [threading.Thread(target=worker, args=(d,), daemon=True) for d in unique_devices]
        for th in threads:
            th.start()
        for th in threads:
            th.join()

        if errors:
            raise RuntimeError(errors[0])
        if result is None:
            return None
        if out is not None:
            if isinstance(out, torch.Tensor):
                if self.additive:
                    out.add_(result.to(out.device))
                else:
                    out.copy_(result.to(out.device))
            else:
                if self.additive:
                    out += result.numpy()
                else:
                    np.copyto(out, result.numpy())
            return out
        return result

    def __repr__(self):
        return (
            f"DynamicOperator("
            f"num_bins={self.num_bins}, "
            f"domain_shape={self.domain_shape}, "
            f"range_shape={self.range_shape})"
        )

    def transpose(self):
        return self._transpose

    def __call__(self, volume, out=None, callback=None):
        return self._fp(volume, out, callback)

    def _device_id(self, t):
        if self._frame_device is not None:
            return self._frame_device[t]
        return self._devices[t % len(self._devices)]

    def device_for(self, t):
        """Return the CUDA device string assigned to frame t."""
        return f'cuda:{self._device_id(t)}'

    def assign_frames(self, frame_lists):
        """Record which device owns which frames, in place.

        ``frame_lists[d]`` lists the frames of ``devices[d]``, and together the
        lists must cover every frame exactly once.  The operator is the single
        store of this map, so device_for and projector creation agree with
        whatever dealt the frames.  It is set by the caller rather than chosen
        here because the right dealing depends on how the solver's maps couple
        frames, which the operator cannot know.  In place, like rebin, since a
        solver already owns and mutates the operator it was given.  Cached
        projectors are dropped so each is rebuilt on its owner's device.
        """
        if len(frame_lists) != len(self._devices):
            raise ValueError(f"{len(frame_lists)} frame lists for "
                             f"{len(self._devices)} devices")
        owner = [None] * self.num_bins
        for d, frames in zip(self._devices, frame_lists):
            for t in frames:
                if owner[t] is not None:
                    raise ValueError(f"frame {t} assigned twice")
                owner[t] = d
        missing = [t for t, d in enumerate(owner) if d is None]
        if missing:
            raise ValueError(f"frames {missing} assigned to no device")
        self._frame_device = owner
        self.astra_compat_operators = {}

    def frame_lists(self):
        """The frames each device owns, in device order."""
        lists = [[] for _ in self._devices]
        pos = {d: i for i, d in enumerate(self._devices)}
        for t in range(self.num_bins):
            lists[pos[self._device_id(t)]].append(t)
        return lists

    def __getitem__(self, index: Union[int, slice, torch.Tensor]):
        if isinstance(index, torch.Tensor):
            if index.numel() == 1:
                index = int(index.item())
            else:
                raise TypeError("Index must be an int, slice, or scalar torch.Tensor")

        if isinstance(index, int):
            return TomosipoOperator(self._get_operator(index))
        elif isinstance(index, slice):
            start, stop, step = index.indices(self.num_bins)
            if step != 1:
                raise NotImplementedError("Step slicing not supported")
            return self._create_sub_operator(start, stop)
        else:
            raise TypeError("Index must be an integer or a slice")

    def _create_sub_operator(self, start, stop):
        """Create a sub-operator for bins [start:stop]."""
        sub_op = DynamicOperator.__new__(DynamicOperator)
        sub_op.astra_compat_operators = {
            i: self.astra_compat_operators[start + i]
            for i in range(stop - start)
            if (start + i) in self.astra_compat_operators
        }
        sub_op.time_stacked_volume_geometry = self.time_stacked_volume_geometry[start:stop]
        sub_op.scan_geometry = self.scan_geometry[start:stop]
        sub_op.voxel_supersampling = self.voxel_supersampling
        sub_op.detector_supersampling = self.detector_supersampling
        sub_op.additive = self.additive
        sub_op._devices = self._devices
        sub_op._device  = self._device
        sub_op._frame_device = (None if self._frame_device is None
                                else self._frame_device[start:stop])
        sub_op._transpose = DynamicBackprojectionOperator(sub_op)
        return sub_op

    def _coerce_range_shape(self, data):
        T, R, P, C = self.range_shape
        if tuple(data.shape) == (T, R, P, C):
            return data
        if data.ndim == 1:
            return data.reshape(T, R, P, C)
        if data.ndim == 3:  # (R, T*P, C) → (T, R, P, C)
            data = data.reshape(R, T, P, C)
            return data.permute(1, 0, 2, 3).contiguous() if isinstance(data, torch.Tensor) \
                   else np.transpose(data, (1, 0, 2, 3))
        raise ValueError(f"Cannot coerce projection shape {tuple(data.shape)} to {(T, R, P, C)}")

    def _coerce_domain_shape(self, vol):
        T, *S = self.domain_shape
        target = (T, *S)
        if tuple(vol.shape) == target:
            return vol
        if vol.ndim == 1:
            return vol.reshape(target)
        if tuple(vol.shape) == (*S, T):  # last dim is T → move to front
            perm = (vol.ndim - 1,) + tuple(range(vol.ndim - 1))
            return vol.permute(*perm).contiguous() if isinstance(vol, torch.Tensor) \
                   else np.transpose(vol, perm)
        if vol.ndim == len(target) - 1 and S[0] == 1 and tuple(S[1:]) == tuple(vol.shape[1:]):
            return vol.unsqueeze(1) if isinstance(vol, torch.Tensor) else np.expand_dims(vol, 1)
        raise ValueError(f"Cannot coerce volume shape {tuple(vol.shape)} to {target}")

    @property
    def T(self):
        return self.transpose()

    @property
    def domain(self):
        return self.time_stacked_volume_geometry

    @property
    def range(self):
        return self.scan_geometry

    @property
    def domain_shape(self):
        return tsd.links.geometry_shape(self.time_stacked_volume_geometry)

    @property
    def range_shape(self):
        return tsd.links.geometry_shape(self.scan_geometry)

    @property
    def num_bins(self):
        return self.time_stacked_volume_geometry.num_bins

    @property
    def devices(self):
        """GPU device ids this operator distributes frames across."""
        return list(self._devices)


class DynamicBackprojectionOperator:
    """Adjoint operator (backprojection) for dynamic tomography."""

    def __init__(self, parent):
        super(DynamicBackprojectionOperator, self).__init__()
        self.parent = parent

    def __call__(self, projection, out=None, callback=None):
        return self.parent._bp(projection, out, callback)

    def transpose(self):
        return self.parent

    def __getitem__(self, index: Union[int, slice]):
        ts_op = self.parent[index]
        return ts_op.T

    @property
    def T(self):
        return self.transpose()

    @property
    def domain(self):
        return self.parent.range

    @property
    def range(self):
        return self.parent.domain

    @property
    def domain_shape(self):
        return self.parent.range_shape

    @property
    def range_shape(self):
        return self.parent.domain_shape

    @property
    def num_bins(self):
        return self.parent.num_bins


class _Adjoint:
    """Adjoint wrapper returned by TomosipoOperator.T."""
    def __init__(self, op):
        self._op = op

    def __call__(self, y, out=None):
        if isinstance(y, torch.Tensor) and not y.is_contiguous():
            y = y.contiguous()
        return self._op.T(y, out)


class TomosipoOperator:
    """Lightweight wrapper for A[i] that handles contiguity."""
    def __init__(self, op):
        self._op = op

    def __call__(self, x, out=None):
        if isinstance(x, torch.Tensor) and not x.is_contiguous():
            x = x.contiguous()
        return self._op(x, out)

    @property
    def T(self):
        return _Adjoint(self._op)

    @property
    def range_shape(self):
        return self._op.range_shape

    @property
    def domain_shape(self):
        return self._op.domain_shape
