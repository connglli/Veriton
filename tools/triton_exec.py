#!/usr/bin/env python3
"""Minimal, Veriton-free Triton MLIR (.ttir/.ttgir/.llir) execution & profile oracle.

Thin wrapper around `triton.compile` and raw `libcuda.so.1` (zero PyTorch dependency):
  - Hardware-independent compilation across named target profiles (--compile-only)
  - Direct GPU execution of raw .ttir/.ttgir/.llir kernels (--arg=...)
  - Veriton-free pre-opt vs post-opt differential execution (--diff)
  - Optional 3-way bit-exact cross-check against `veriton-eval` (--compare-eval)
"""
import argparse
import ctypes
import os
import re
import subprocess
import sys
import tempfile

import numpy as np

# Built-in target profiles: name -> (backend, arch, warp_size)
PROFILES = {
    "sm75": ("cuda", 75, 32),
    "sm80": ("cuda", 80, 32),
    "sm86": ("cuda", 86, 32),
    "sm89": ("cuda", 89, 32),
    "sm90": ("cuda", 90, 32),
    "sm100": ("cuda", 100, 32),
    "gfx90a": ("hip", "gfx90a", 64),
    "gfx942": ("hip", "gfx942", 64),
}

DTYPE_MAP = {
    "i1": np.bool_, "i8": np.int8, "i16": np.int16, "i32": np.int32, "i64": np.int64,
    "u8": np.uint8, "u16": np.uint16, "u32": np.uint32, "u64": np.uint64,
    "f16": np.float16, "f32": np.float32, "f64": np.float64,
}


def _import_triton():
    """Import installed `triton`, ignoring any bare checkout dir named `triton/` in CWD."""
    cleaned = []
    for p in sys.path:
        cand = os.path.join(p or os.getcwd(), "triton")
        if os.path.isdir(cand) and not os.path.isfile(os.path.join(cand, "__init__.py")):
            continue
        cleaned.append(p)
    sys.path[:] = cleaned
    import triton
    from triton.backends.compiler import GPUTarget
    return triton, GPUTarget


def eval_init_byte(addr: int) -> int:
    """Matches Veriton's EvalState::initByte(uint64_t a) for 3-way memory cross-checks."""
    h = (addr * 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF
    return ((h >> 24) ^ (h >> 8) ^ 0x5A) & 0xFF


def detect_cuda_arch():
    """Return (major*10 + minor, device_name) for CUDA device 0, or None if unavailable."""
    try:
        cu = ctypes.CDLL("libcuda.so.1")
        if cu.cuInit(0) != 0:
            return None
        dev = ctypes.c_int()
        if cu.cuDeviceGet(ctypes.byref(dev), 0) != 0:
            return None
        maj, mn = ctypes.c_int(), ctypes.c_int()
        if cu.cuDeviceGetAttribute(ctypes.byref(maj), 75, dev) != 0:
            return None
        if cu.cuDeviceGetAttribute(ctypes.byref(mn), 76, dev) != 0:
            return None
        name = ctypes.create_string_buffer(128)
        cu.cuDeviceGetName(name, 128, dev)
        return maj.value * 10 + mn.value, name.value.decode("utf-8", errors="replace")
    except OSError:
        return None


def resolve_target(profile: str, GPUTarget):
    if profile == "auto":
        det = detect_cuda_arch()
        if det is not None:
            return GPUTarget("cuda", det[0], 32)
        return GPUTarget("cuda", 80, 32)
    if profile not in PROFILES:
        raise ValueError(f"Unknown profile {profile!r}; choose from: auto, {', '.join(PROFILES)}")
    backend, arch, warp = PROFILES[profile]
    return GPUTarget(backend, arch, warp)


class CudaBuf:
    """Minimal libcuda.so.1 buffer implementing Triton's kernel-arg tensor protocol."""

    _cu = None
    _ctx = None

    @classmethod
    def init_cuda(cls):
        if cls._cu is None:
            cls._cu = ctypes.CDLL("libcuda.so.1")
            assert cls._cu.cuInit(0) == 0, "cuInit failed"
            dev = ctypes.c_int()
            assert cls._cu.cuDeviceGet(ctypes.byref(dev), 0) == 0, "cuDeviceGet failed"
            ctx = ctypes.c_void_p()
            assert cls._cu.cuDevicePrimaryCtxRetain(ctypes.byref(ctx), dev) == 0
            assert cls._cu.cuCtxSetCurrent(ctx) == 0
            cls._ctx = ctx

    @classmethod
    def sync(cls):
        if cls._cu is not None:
            assert cls._cu.cuCtxSynchronize() == 0, "cuCtxSynchronize failed"

    def __init__(self, arr: np.ndarray):
        self.init_cuda()
        self._arr = np.ascontiguousarray(arr)
        self.dtype = self._arr.dtype
        self._ptr = ctypes.c_uint64()
        sz = max(1, self._arr.nbytes)
        assert self._cu.cuMemAlloc_v2(ctypes.byref(self._ptr), sz) == 0
        if self._arr.nbytes:
            assert self._cu.cuMemcpyHtoD_v2(self._ptr, self._arr.ctypes.data, self._arr.nbytes) == 0

    @property
    def shape(self): return self._arr.shape
    @property
    def ndim(self): return self._arr.ndim
    def data_ptr(self) -> int: return self._ptr.value
    def element_size(self) -> int: return self._arr.itemsize
    def numel(self) -> int: return self._arr.size
    def storage_offset(self) -> int: return 0
    def size(self, dim=None): return self._arr.shape if dim is None else self._arr.shape[dim]
    def stride(self, dim=None):
        st = tuple(s // max(1, self._arr.itemsize) for s in self._arr.strides)
        return st if dim is None else st[dim]

    def numpy(self) -> np.ndarray:
        out = np.empty_like(self._arr)
        if self._arr.nbytes:
            assert self._cu.cuMemcpyDtoH_v2(out.ctypes.data, self._ptr, self._arr.nbytes) == 0
        return out

    def __del__(self):
        if getattr(self, "_ptr", None) and self._ptr.value:
            self._cu.cuMemFree_v2(self._ptr)
            self._ptr.value = 0


def parse_arg_spec(idx: int, spec: str):
    """Parse `<idx>=<kind>:<dtype>[:<val>]` into (host_value_or_ndarray, is_buf, eval_arg_str, eval_base)."""
    parts = spec.split(":", 2)
    if parts[0] in ("buf", "evalbuf"):
        kind, dt_name, rest = parts[0], parts[1], parts[2]
        dt = np.dtype(DTYPE_MAP[dt_name])
        base_addr = 0x10000 + idx * 0x10000
        if kind == "evalbuf":
            n = int(rest, 0)
            raw = bytes(eval_init_byte(base_addr + k) for k in range(n * dt.itemsize))
            arr = np.frombuffer(raw, dtype=dt).copy()
        elif "," in rest:
            vals = [float(x) if dt.kind == "f" else int(x, 0) for x in rest.split(",")]
            arr = np.array(vals, dtype=dt)
        else:
            arr = np.zeros(int(rest, 0), dtype=dt)
        return arr, True, f"0x{base_addr:x}", base_addr
    dt_name, raw_val = parts[0], parts[1]
    dt = np.dtype(DTYPE_MAP[dt_name])
    val = float(raw_val) if dt.kind == "f" else int(raw_val, 0)
    return (float(val) if dt.kind == "f" else int(val)), False, raw_val, None


def compile_ir(path: str, profile: str, stage: str, num_warps: int, num_stages: int):
    triton, GPUTarget = _import_triton()
    target = resolve_target(profile, GPUTarget)
    ext = os.path.splitext(path)[1]
    tmp_path = None
    src_path = path
    if ext not in (".ttir", ".ttgir", ".llir", ".ptx"):
        with open(path, "r") as f:
            txt = f.read()
        with tempfile.NamedTemporaryFile("w", suffix=f".{stage}", delete=False) as tf:
            tf.write(txt)
            tmp_path = tf.name
        src_path = tmp_path
    try:
        return triton.compile(src_path, target=target,
                              options={"num_warps": num_warps, "num_stages": num_stages})
    finally:
        if tmp_path and os.path.exists(tmp_path):
            os.remove(tmp_path)


def execute_ir(path: str, arg_specs: dict, grid: tuple, profile: str, stage: str,
               num_warps: int, num_stages: int):
    compiled = compile_ir(path, profile, stage, num_warps, num_stages)
    ordered_idxs = sorted(arg_specs.keys())
    runtime_args = []
    bufs = {}
    for idx in ordered_idxs:
        val, is_buf, _, base = arg_specs[idx]
        if is_buf:
            cb = CudaBuf(val)
            bufs[idx] = (cb, base)
            runtime_args.append(cb)
        else:
            runtime_args.append(val)
    compiled[grid](*runtime_args)
    CudaBuf.sync()
    return {idx: (cb.numpy(), base) for idx, (cb, base) in bufs.items()}


def compare_with_eval(eval_bin: str, path: str, arg_specs: dict, gpu_bufs: dict) -> bool:
    cmd = [eval_bin, "--eval", "--dump-mem"]
    for idx in sorted(arg_specs.keys()):
        cmd.append(f"--arg={idx}={arg_specs[idx][2]}")
    cmd.append(path)
    p = subprocess.run(cmd, capture_output=True, text=True)
    if p.returncode != 0:
        print(f"EVAL_COMPARE_ERROR (rc={p.returncode}):\n{p.stdout}{p.stderr}", file=sys.stderr)
        return False
    eval_mem = {}
    for line in p.stdout.splitlines():
        m = re.match(r"^\s*mem\[0x([0-9a-fA-F]+)\]\s*=\s*(\S+)$", line)
        if m:
            addr = int(m.group(1), 16)
            eval_mem[addr] = None if m.group(2) == "poison" else int(m.group(2), 16)
    mismatches = 0
    for idx, (arr, base) in gpu_bufs.items():
        gpu_bytes = arr.tobytes()
        for off, gb in enumerate(gpu_bytes):
            addr = base + off
            if addr in eval_mem:
                eb = eval_mem[addr]
                if eb is None or eb != gb:
                    print(f"MISMATCH buf[{idx}]+{off} (0x{addr:x}): gpu=0x{gb:02x} eval={eb}")
                    mismatches += 1
                    if mismatches >= 8:
                        return False
    return mismatches == 0


def main():
    ap = argparse.ArgumentParser(description="Minimal Triton MLIR execution & profile oracle")
    ap.add_argument("inputs", nargs="*", help="Input .ttir/.ttgir/.llir/.mlir file(s)")
    ap.add_argument("--profile", default="auto", help="Target profile (auto, sm75, sm80, sm90, sm100, gfx942, ...)")
    ap.add_argument("--stage", default="ttir", choices=["ttir", "ttgir", "llir"], help="IR stage for .mlir inputs")
    ap.add_argument("--grid", default="1,1,1", help="Launch grid X,Y,Z")
    ap.add_argument("--num-warps", type=int, default=4)
    ap.add_argument("--num-stages", type=int, default=2)
    ap.add_argument("--arg", action="append", default=[], help="Typed arg: <idx>=<dtype>:<val> | <idx>=buf:<dtype>:<n|v0,v1> | <idx>=evalbuf:<dtype>:<n>")
    ap.add_argument("--compile-only", action="store_true", help="Compile for --profile without executing on GPU")
    ap.add_argument("--diff", action="store_true", help="Differentially run two IR files on GPU and compare outputs")
    ap.add_argument("--compare-eval", default="", help="Path to veriton-eval binary for 3-way GPU vs eval byte check")
    ap.add_argument("--check-gpu", action="store_true", help="Exit 0 if Triton + CUDA GPU is available")
    ap.add_argument("--list-profiles", action="store_true", help="Print built-in target profiles and exit")
    ns = ap.parse_args()

    if ns.list_profiles:
        for k, (be, arch, w) in PROFILES.items():
            print(f"{k}: backend={be} arch={arch} warp_size={w}")
        return 0

    if ns.check_gpu:
        det = detect_cuda_arch()
        if det is None:
            return 1
        try:
            _import_triton()
        except Exception:
            return 1
        print(f"cuda:sm{det[0]} ({det[1]})")
        return 0

    if not ns.inputs:
        ap.error("missing input IR file(s)")

    if ns.compile_only:
        c = compile_ir(ns.inputs[0], ns.profile, ns.stage, ns.num_warps, ns.num_stages)
        print(f"COMPILED profile={ns.profile} stages={','.join(c.asm.keys())}")
        return 0

    grid = tuple(int(x) for x in ns.grid.split(","))
    arg_specs = {}
    for raw in ns.arg:
        idx_s, spec = raw.split("=", 1)
        idx = int(idx_s)
        arg_specs[idx] = parse_arg_spec(idx, spec)

    if ns.diff:
        if len(ns.inputs) != 2:
            ap.error("--diff requires exactly 2 input IR files")
        b0 = execute_ir(ns.inputs[0], arg_specs, grid, ns.profile, ns.stage, ns.num_warps, ns.num_stages)
        b1 = execute_ir(ns.inputs[1], arg_specs, grid, ns.profile, ns.stage, ns.num_warps, ns.num_stages)
        diff = False
        for idx in sorted(b0.keys()):
            a0, a1 = b0[idx][0], b1[idx][0]
            if a0.tobytes() != a1.tobytes():
                print(f"GPU_DIFF buf[{idx}]: pre={a0.tolist()} != post={a1.tolist()}")
                diff = True
        if not diff:
            print("GPU_MATCH: all output buffers identical")
        return 1 if diff else 0

    bufs = execute_ir(ns.inputs[0], arg_specs, grid, ns.profile, ns.stage, ns.num_warps, ns.num_stages)
    for idx in sorted(bufs.keys()):
        print(f"buf[{idx}] = {bufs[idx][0].tolist()}")

    if ns.compare_eval:
        if compare_with_eval(ns.compare_eval, ns.inputs[0], arg_specs, bufs):
            print("ORACLE_MATCH: GPU output matches veriton-eval bit-for-bit")
            return 0
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
