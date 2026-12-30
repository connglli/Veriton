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
import math
import os
import re
import struct
import subprocess
import sys
import tempfile
from typing import NamedTuple

# Built-in target profiles: name -> (backend, arch, warp_size)
PROFILES = {
  "sm75": ("cuda", 75, 32),
  "sm80": ("cuda", 80, 32),
  "sm86": ("cuda", 86, 32),
  "sm89": ("cuda", 89, 32),
  "sm90": ("cuda", 90, 32),
  "sm100": ("cuda", 100, 32),
  "sm103": ("cuda", 103, 32),
  "gfx90a": ("hip", "gfx90a", 64),
  "gfx942": ("hip", "gfx942", 64),
  "gfx950": ("hip", "gfx950", 64),
  "gfx1100": ("hip", "gfx1100", 32),
  "gfx1200": ("hip", "gfx1200", 32),
  "gfx1250": ("hip", "gfx1250", 32),
}


class CudaRuntimeError(RuntimeError):
  """GPU execution trap or memory fault (e.g. misaligned/illegal address, assert)."""

  def __init__(self, code: int, name: str):
    super().__init__(f"{name} (rc={code})")
    self.code = code
    self.name = name


_NP_MOD = None


def _np():
  global _NP_MOD
  if _NP_MOD is None:
    import numpy as np

    _NP_MOD = np
  return _NP_MOD


class ArgSpec(NamedTuple):
  value: object
  kind: str
  eval_arg: str
  base: int | None
  dtype: str


# dtype_name -> (numpy_dtype_name, kind_tag, nan_exp_mask, nan_man_mask)
# nan_exp_mask is None for non-float dtypes; nan_man_mask == 0 means all-ones payload is NaN.
DTYPE_SPECS = {
  "i1": ("bool_", "bool", None, None),
  "i8": ("int8", "int", None, None),
  "i16": ("int16", "int", None, None),
  "i32": ("int32", "int", None, None),
  "i64": ("int64", "int", None, None),
  "u8": ("uint8", "int", None, None),
  "u16": ("uint16", "int", None, None),
  "u32": ("uint32", "int", None, None),
  "u64": ("uint64", "int", None, None),
  "f16": ("float16", "float", 0x7C00, 0x03FF),
  "f32": ("float32", "float", 0x7F800000, 0x007FFFFF),
  "f64": ("float64", "float", 0x7FF0000000000000, 0x000FFFFFFFFFFFFF),
  "bf16": ("uint16", "raw", 0x7F80, 0x007F),
  "f8E4M3FN": ("uint8", "raw", 0x7F, 0),
  "fp8e4nv": ("uint8", "raw", 0x7F, 0),
  "f8E5M2": ("uint8", "raw", 0x7C, 0x03),
  "fp8e5": ("uint8", "raw", 0x7C, 0x03),
}

_CUDA_SIGNATURES = {
  "cuInit": ([ctypes.c_uint], ctypes.c_int),
  "cuDeviceGet": ([ctypes.POINTER(ctypes.c_int), ctypes.c_int], ctypes.c_int),
  "cuDeviceGetAttribute": (
    [ctypes.POINTER(ctypes.c_int), ctypes.c_int, ctypes.c_int],
    ctypes.c_int,
  ),
  "cuDeviceGetName": ([ctypes.c_char_p, ctypes.c_int, ctypes.c_int], ctypes.c_int),
  "cuDevicePrimaryCtxRetain": ([ctypes.POINTER(ctypes.c_void_p), ctypes.c_int], ctypes.c_int),
  "cuCtxSetCurrent": ([ctypes.c_void_p], ctypes.c_int),
  "cuCtxSynchronize": ([], ctypes.c_int),
  "cuGetErrorName": ([ctypes.c_int, ctypes.POINTER(ctypes.c_char_p)], ctypes.c_int),
  "cuMemAlloc_v2": ([ctypes.POINTER(ctypes.c_uint64), ctypes.c_size_t], ctypes.c_int),
  "cuMemFree_v2": ([ctypes.c_uint64], ctypes.c_int),
  "cuMemcpyHtoD_v2": ([ctypes.c_uint64, ctypes.c_void_p, ctypes.c_size_t], ctypes.c_int),
  "cuMemcpyDtoH_v2": ([ctypes.c_void_p, ctypes.c_uint64, ctypes.c_size_t], ctypes.c_int),
}


def _load_libcuda():
  cu = ctypes.CDLL("libcuda.so.1")
  for fn_name, (argtypes, restype) in _CUDA_SIGNATURES.items():
    fn = getattr(cu, fn_name)
    fn.argtypes = argtypes
    fn.restype = restype
  return cu


def _dtype_info(name: str):
  """Return (numpy_dtype, kind_tag) where kind_tag is 'bool'|'int'|'float'|'raw'."""
  if name not in DTYPE_SPECS:
    raise ValueError(f"Unsupported dtype {name!r}; supported: {', '.join(DTYPE_SPECS)}")
  np = _np()
  np_name, tag, _, _ = DTYPE_SPECS[name]
  return np.dtype(getattr(np, np_name)), tag


def _is_float_dtype(name: str) -> bool:
  spec = DTYPE_SPECS.get(name)
  return spec is not None and spec[2] is not None


def _is_nan_bits(raw: int, name: str) -> bool:
  spec = DTYPE_SPECS.get(name)
  if spec is None or spec[2] is None:
    return False
  exp_mask, man_mask = spec[2], spec[3]
  return (raw & exp_mask) == exp_mask and (man_mask == 0 or (raw & man_mask) != 0)


def _raw_elems_equal(r0: int, r1: int, dt_name: str, allow_nan_equiv: bool) -> bool:
  if r0 == r1:
    return True
  return allow_nan_equiv and _is_nan_bits(r0, dt_name) and _is_nan_bits(r1, dt_name)


def _buffers_equal(a0, a1, dt_name: str) -> bool:
  b0, b1 = a0.tobytes(), a1.tobytes()
  if b0 == b1:
    return True
  if len(b0) != len(b1) or not _is_float_dtype(dt_name):
    return False
  esz = a0.itemsize
  for off in range(0, len(b0), esz):
    r0 = int.from_bytes(b0[off : off + esz], "little")
    r1 = int.from_bytes(b1[off : off + esz], "little")
    if not _raw_elems_equal(r0, r1, dt_name, allow_nan_equiv=True):
      return False
  return True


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

  if not hasattr(triton, "compile"):
    raise ImportError("Imported `triton` module does not provide `triton.compile`")
  return triton, GPUTarget


def eval_init_byte(addr: int) -> int:
  """Matches Veriton's EvalState::initByte(uint64_t a) for 3-way memory cross-checks."""
  h = (addr * 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF
  return ((h >> 24) ^ (h >> 8) ^ 0x5A) & 0xFF


def detect_cuda_arch():
  """Return (major*10 + minor, device_name) for CUDA device 0, or None if unavailable."""
  try:
    cu = _load_libcuda()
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


def _validate_profile(profile: str, require_cuda: bool = False):
  if profile == "auto":
    return None
  if profile not in PROFILES:
    raise ValueError(f"Unknown profile {profile!r}; choose from: auto, {', '.join(PROFILES)}")
  spec = PROFILES[profile]
  if require_cuda and spec[0] != "cuda":
    raise ValueError(
      f"Cannot execute non-CUDA profile {profile!r} on CUDA GPU; pass --compile-only"
    )
  return spec


def resolve_target(profile: str, GPUTarget):
  spec = _validate_profile(profile)
  if spec is None:
    det = detect_cuda_arch()
    return GPUTarget("cuda", det[0] if det is not None else 80, 32)
  return GPUTarget(*spec)


class CudaBuf:
  """Minimal libcuda.so.1 buffer implementing Triton's kernel-arg tensor protocol."""

  _cu = None
  _ctx = None

  @classmethod
  def init_cuda(cls):
    if cls._cu is None:
      cu = _load_libcuda()
      if cu.cuInit(0) != 0:
        raise RuntimeError("cuInit failed")
      dev = ctypes.c_int()
      if cu.cuDeviceGet(ctypes.byref(dev), 0) != 0:
        raise RuntimeError("cuDeviceGet failed")
      ctx = ctypes.c_void_p()
      if cu.cuDevicePrimaryCtxRetain(ctypes.byref(ctx), dev) != 0:
        raise RuntimeError("cuDevicePrimaryCtxRetain failed")
      if cu.cuCtxSetCurrent(ctx) != 0:
        raise RuntimeError("cuCtxSetCurrent failed")
      cls._cu = cu
      cls._ctx = ctx

  @classmethod
  def sync(cls):
    if cls._cu is not None:
      rc = cls._cu.cuCtxSynchronize()
      if rc != 0:
        name_p = ctypes.c_char_p()
        if cls._cu.cuGetErrorName(rc, ctypes.byref(name_p)) == 0 and name_p.value:
          name = name_p.value.decode("utf-8", errors="replace")
        else:
          name = f"CUDA_ERROR_{rc}"
        raise CudaRuntimeError(rc, name)

  def __init__(self, arr):
    np = _np()
    self.init_cuda()
    self._arr = np.ascontiguousarray(arr)
    self.dtype = self._arr.dtype
    self._ptr = ctypes.c_uint64()
    sz = max(1, int(self._arr.nbytes))
    if self._cu.cuMemAlloc_v2(ctypes.byref(self._ptr), sz) != 0:
      raise RuntimeError(f"cuMemAlloc_v2 failed for {sz} bytes")
    if self._arr.nbytes:
      rc = self._cu.cuMemcpyHtoD_v2(
        self._ptr, ctypes.c_void_p(self._arr.ctypes.data), int(self._arr.nbytes)
      )
      if rc != 0:
        raise RuntimeError(f"cuMemcpyHtoD_v2 failed (rc={rc})")

  @property
  def shape(self):
    return self._arr.shape

  @property
  def ndim(self):
    return self._arr.ndim

  def data_ptr(self) -> int:
    return self._ptr.value

  def element_size(self) -> int:
    return self._arr.itemsize

  def numel(self) -> int:
    return self._arr.size

  def storage_offset(self) -> int:
    return 0

  def size(self, dim=None):
    return self._arr.shape if dim is None else self._arr.shape[dim]

  def stride(self, dim=None):
    st = tuple(s // max(1, self._arr.itemsize) for s in self._arr.strides)
    return st if dim is None else st[dim]

  def numpy(self):
    np = _np()
    out = np.empty_like(self._arr)
    if self._arr.nbytes:
      rc = self._cu.cuMemcpyDtoH_v2(
        ctypes.c_void_p(out.ctypes.data), self._ptr, int(self._arr.nbytes)
      )
      if rc != 0:
        raise RuntimeError(f"cuMemcpyDtoH_v2 failed (rc={rc})")
    return out

  def __del__(self):
    if getattr(self, "_ptr", None) and self._ptr.value and self._cu is not None:
      self._cu.cuMemFree_v2(self._ptr)
      self._ptr.value = 0


def _f32_to_bf16_rne(val: float) -> int:
  """Convert a Python float to IEEE-754 RNE 16-bit bfloat16 raw bits."""
  try:
    u32 = struct.unpack("<I", struct.pack("<f", val))[0]
  except OverflowError:
    return 0xFF80 if math.copysign(1.0, val) < 0 else 0x7F80
  if (u32 & 0x7FFFFFFF) > 0x7F800000:
    return ((u32 >> 16) | 0x0040) & 0xFFFF
  return ((u32 + 0x7FFF + ((u32 >> 16) & 1)) >> 16) & 0xFFFF


def _float_to_fp8_rne(val: float, dt_name: str, raw: str = "") -> int:
  """Convert a Python float to exact RNE 8-bit OCP FP8 (f8E4M3FN / f8E5M2) raw bits."""
  is_e4 = dt_name in ("f8E4M3FN", "fp8e4nv")
  sign = 0x80 if math.copysign(1.0, val) < 0 else 0
  if math.isnan(val):
    return sign | (0x7F if is_e4 else 0x7E)
  if math.isinf(val):
    if is_e4:
      raise ValueError(f"{dt_name} does not support infinity: {raw!r}")
    return sign | 0x7C
  av = abs(val)
  if av == 0.0:
    return sign
  # Round-to-nearest-even against the finite grid of 127 (E4M3FN) or 124 (E5M2) magnitudes.
  if is_e4:
    mbits, bias, max_code, overflow_val, overflow_code = 3, 7, 0x7E, 480.0, 0x7F
  else:
    mbits, bias, max_code, overflow_val, overflow_code = 2, 15, 0x7B, 65536.0, 0x7C
  sub_scale = 2.0 ** (1 - bias - mbits)
  best_code = 0
  best_val = 0.0
  for code in range(max_code + 1):
    exp = code >> mbits
    man = code & ((1 << mbits) - 1)
    cur = man * sub_scale if exp == 0 else (1.0 + man / (1 << mbits)) * (2.0 ** (exp - bias))
    if cur >= av:
      lo_d = av - best_val
      hi_d = cur - av
      if hi_d < lo_d or (hi_d == lo_d and (code & 1) == 0):
        return sign | code
      return sign | best_code
    best_code, best_val = code, cur
  lo_d = av - best_val
  hi_d = overflow_val - av
  if hi_d < lo_d or (hi_d == lo_d and (overflow_code & 1) == 0):
    return sign | overflow_code
  return sign | max_code


_ALLOWED_SPECIAL_FLOATS = {
  "inf",
  "+inf",
  "-inf",
  "Inf",
  "+Inf",
  "-Inf",
  "nan",
  "+nan",
  "-nan",
  "NaN",
  "+NaN",
  "-NaN",
}


def _parse_strict_int(raw: str) -> int:
  """Parse decimal, 0x/#x hex, or 0b/#b binary integer; reject Python-only '_' and octal."""
  s = raw.strip()
  if not s or "_" in s:
    raise ValueError(f"Invalid integer literal: {raw!r}")
  neg = False
  if s[0] in "+-":
    neg = s[0] == "-"
    body = s[1:]
  else:
    body = s
  if not body or body[0] in "+-":
    raise ValueError(f"Invalid integer literal: {raw!r}")
  lo = body.lower()
  if lo.startswith("0o"):
    raise ValueError(f"Octal integer literal {raw!r} is not supported")
  if lo.startswith(("0x", "#x")):
    val = int(body[2:], 16)
  elif lo.startswith(("0b", "#b")):
    val = int(body[2:], 2)
  elif body.isdigit():
    val = int(body, 10)
  else:
    raise ValueError(f"Invalid integer literal: {raw!r}")
  return -val if neg else val


def _parse_strict_float(raw: str) -> float:
  """Parse decimal or APFloat-compatible inf/nan float; reject '_' and Python-only spellings."""
  s = raw.strip()
  if not s or "_" in s:
    raise ValueError(f"Invalid float literal: {raw!r}")
  if s in _ALLOWED_SPECIAL_FLOATS:
    return float(s)
  if s.lower() in (
    "inf",
    "+inf",
    "-inf",
    "infinity",
    "+infinity",
    "-infinity",
    "nan",
    "+nan",
    "-nan",
  ):
    raise ValueError(
      f"Unsupported float spelling {raw!r}; use inf/+inf/-inf/nan/NaN compatible with veriton-eval"
    )
  return float(s)


def _parse_float_hex_bits(raw: str):
  """Return parsed raw hex integer for 0x/#x float bit literals, or None for decimal literals."""
  s = raw.strip()
  if "_" in s:
    raise ValueError(f"Invalid float literal: {raw!r}")
  lo = s.lower()
  if lo.startswith(("-0x", "+0x", "-#x", "+#x")):
    raise ValueError(
      f"Signed hex float literal {raw!r} is unsupported; use unsigned 0x... raw IEEE bits"
    )
  if lo.startswith(("0x", "#x")):
    return int(s[2:], 16)
  return None


def _pack_scalar_float(raw: str, dt, dt_name: str):
  """Parse scalar float and return (runtime_float, exact_hex_eval_arg) with bit-exact parity."""
  bits = _parse_float_hex_bits(raw)
  width_bits = 16 if dt_name == "bf16" else dt.itemsize * 8
  mask = (1 << width_bits) - 1
  if bits is not None:
    if bits < 0 or bits > mask:
      raise ValueError(f"Hex float literal {raw!r} exceeds {width_bits}-bit {dt_name}")
    if dt_name == "bf16":
      fval = struct.unpack("<f", struct.pack("<I", bits << 16))[0]
      return fval, f"0x{bits:04x}"
    if dt.itemsize == 2:
      fval = float(_np().frombuffer(struct.pack("<H", bits), dtype=_np().float16)[0])
      actual = int(_np().array([fval], dtype=_np().float16).view(_np().uint16)[0])
      return fval, f"0x{actual:04x}"
    if dt.itemsize == 4:
      fval = struct.unpack("<f", struct.pack("<I", bits))[0]
      actual = struct.unpack("<I", struct.pack("<f", fval))[0]
      return fval, f"0x{actual:08x}"
    fval = struct.unpack("<d", struct.pack("<Q", bits))[0]
    actual = struct.unpack("<Q", struct.pack("<d", fval))[0]
    return fval, f"0x{actual:016x}"

  fval = _parse_strict_float(raw)
  if dt_name == "bf16":
    b16 = _f32_to_bf16_rne(fval)
    return struct.unpack("<f", struct.pack("<I", b16 << 16))[0], f"0x{b16:04x}"
  if dt.itemsize == 2:
    b16 = int(_np().array([fval], dtype=_np().float16).view(_np().uint16)[0])
    return float(_np().frombuffer(struct.pack("<H", b16), dtype=_np().float16)[0]), f"0x{b16:04x}"
  if dt.itemsize == 4:
    try:
      b32 = struct.unpack("<I", struct.pack("<f", fval))[0]
    except OverflowError:
      b32 = 0xFF800000 if math.copysign(1.0, fval) < 0 else 0x7F800000
    return struct.unpack("<f", struct.pack("<I", b32))[0], f"0x{b32:08x}"
  b64 = struct.unpack("<Q", struct.pack("<d", fval))[0]
  return fval, f"0x{b64:016x}"


def _fit_int_for_dtype(v: int, dt, raw: str) -> int:
  """Validate and fit integer `v` into `dt` (avoiding NumPy 2.x OverflowError on signed/unsigned wraps)."""
  bits = dt.itemsize * 8
  lo_signed = -(1 << (bits - 1))
  hi_unsigned = (1 << bits) - 1
  if v < lo_signed or v > hi_unsigned:
    raise ValueError(f"Integer literal {raw!r} out of range for {dt}")
  masked = v & hi_unsigned
  if dt.kind == "i" and masked >= (1 << (bits - 1)):
    return masked - (1 << bits)
  return masked


def _parse_raw_float_bits(raw: str, dt_name: str) -> int:
  """Parse a single bf16 or fp8 buffer token (hex bits or decimal float) into raw uint bits."""
  width_bits = 16 if dt_name == "bf16" else 8
  mask = (1 << width_bits) - 1
  bits = _parse_float_hex_bits(raw)
  if bits is not None:
    if bits < 0 or bits > mask:
      raise ValueError(f"Hex float literal {raw!r} exceeds {width_bits}-bit {dt_name}")
    return bits
  fval = _parse_strict_float(raw)
  if dt_name == "bf16":
    return _f32_to_bf16_rne(fval)
  return _float_to_fp8_rne(fval, dt_name, raw)


def _parse_scalar_val(raw: str, dt, tag: str, dt_name: str = ""):
  s = raw.strip()
  lo = s.lower()
  if tag == "bool":
    if lo in ("true", "1"):
      return 1
    if lo in ("false", "0"):
      return 0
    return _parse_strict_int(s) & 1
  if tag == "float" or dt_name == "bf16":
    fval, _ = _pack_scalar_float(raw, dt, dt_name)
    return fval
  if tag == "raw":
    return _parse_raw_float_bits(raw, dt_name)
  v = _parse_strict_int(s)
  return _fit_int_for_dtype(v, dt, raw)


def _parse_float_bits_array(tokens: list, dt):
  """Parse float buffer tokens preserving exact raw bit patterns (including sNaN) for hex literals."""
  np = _np()
  uint_dt = {2: np.uint16, 4: np.uint32, 8: np.uint64}[dt.itemsize]
  mask = (1 << (dt.itemsize * 8)) - 1
  raw_u = np.empty(len(tokens), dtype=uint_dt)
  for i, raw in enumerate(tokens):
    bits = _parse_float_hex_bits(raw)
    if bits is not None:
      if bits < 0 or bits > mask:
        raise ValueError(f"Hex float literal {raw!r} exceeds {dt.itemsize * 8}-bit {dt}")
      raw_u[i] = bits
    else:
      raw_u[i] = np.array([_parse_strict_float(raw)], dtype=dt).view(uint_dt)[0]
  return raw_u.view(dt)


def _is_single_float_literal(rest: str) -> bool:
  s = rest.strip()
  if not s:
    return False
  lo = s.lower()
  if lo.startswith(("0x", "#x", "-0x", "+0x", "-#x", "+#x")):
    return True
  if s in _ALLOWED_SPECIAL_FLOATS or lo in (
    "inf",
    "+inf",
    "-inf",
    "infinity",
    "+infinity",
    "-infinity",
    "nan",
    "+nan",
    "-nan",
  ):
    return True
  return "." in s or "e" in lo or s.startswith(("-", "+"))


def _parse_buf_tokens(tokens: list, dt, tag: str, dt_name: str = ""):
  np = _np()
  if tag == "float":
    return _parse_float_bits_array(tokens, dt)
  if tag == "raw":
    vals = [_parse_raw_float_bits(x, dt_name) for x in tokens]
    return np.array(vals, dtype=dt)
  vals = [_parse_scalar_val(x, dt, tag, dt_name) for x in tokens]
  return np.array(vals, dtype=dt)


def parse_all_args(raw_args: list):
  """Parse --arg entries into {idx: (val_or_ndarray, kind, eval_arg_str, eval_base, dt_name)}."""
  np = _np()
  parsed_raw = {}
  for raw in raw_args:
    if "=" not in raw:
      raise ValueError(f"Malformed --arg {raw!r}; expected <idx>=<spec>")
    idx_s, spec = raw.split("=", 1)
    idx = _parse_strict_int(idx_s)
    if idx < 0:
      raise ValueError(f"Negative --arg index: {idx}")
    if idx in parsed_raw:
      raise ValueError(f"Duplicate --arg index: {idx}")
    parsed_raw[idx] = spec

  if parsed_raw:
    expected = list(range(max(parsed_raw.keys()) + 1))
    if sorted(parsed_raw.keys()) != expected:
      missing = [k for k in expected if k not in parsed_raw]
      raise ValueError(f"Non-contiguous --arg indices; missing: {missing}")

  arg_specs = {}
  next_base = 0x10000
  for idx in sorted(parsed_raw.keys()):
    spec = parsed_raw[idx]
    parts = spec.split(":", 2)
    if parts[0] in ("buf", "evalbuf"):
      if len(parts) != 3:
        raise ValueError(f"Malformed buffer --arg {spec!r}; expected {parts[0]}:<dtype>:<n|v0,v1>")
      kind, dt_name, rest = parts
      rest = rest.strip()
      dt, tag = _dtype_info(dt_name)
      base_addr = next_base
      if kind == "evalbuf":
        n = _parse_strict_int(rest)
        if n < 0:
          raise ValueError(f"Negative buffer length in {spec!r}")
        raw_bytes = bytearray(eval_init_byte(base_addr + k) for k in range(n * dt.itemsize))
        if tag == "bool":
          for k in range(len(raw_bytes)):
            raw_bytes[k] &= 1
        arr = np.frombuffer(bytes(raw_bytes), dtype=dt).copy()
      elif rest.startswith("[") and rest.endswith("]"):
        inner = rest[1:-1].strip()
        if not inner:
          arr = np.zeros(0, dtype=dt)
        else:
          arr = _parse_buf_tokens(inner.split(","), dt, tag, dt_name)
      elif "," in rest:
        arr = _parse_buf_tokens(rest.split(","), dt, tag, dt_name)
      else:
        if tag in ("float", "raw") and _is_single_float_literal(rest):
          arr = _parse_buf_tokens([rest], dt, tag, dt_name)
        else:
          n = _parse_strict_int(rest)
          if n < 0:
            raise ValueError(f"Negative buffer length in {spec!r}")
          arr = np.zeros(n, dtype=dt)
      span = max(0x10000, ((int(arr.nbytes) + 0xFFFF) // 0x10000) * 0x10000)
      next_base = base_addr + span
      arg_specs[idx] = ArgSpec(arr, kind, f"0x{base_addr:x}", base_addr, dt_name)
    else:
      if len(parts) != 2:
        raise ValueError(f"Malformed scalar --arg {spec!r}; expected <dtype>:<val>")
      dt_name, raw_val = parts
      dt, tag = _dtype_info(dt_name)
      if tag == "float" or dt_name == "bf16":
        val, eval_arg = _pack_scalar_float(raw_val, dt, dt_name)
      elif tag == "raw":
        val = _parse_raw_float_bits(raw_val, dt_name)
        eval_arg = f"0x{val:02x}"
      elif tag == "bool":
        val = _parse_scalar_val(raw_val, dt, tag, dt_name)
        eval_arg = str(val)
      else:
        val = _parse_scalar_val(raw_val, dt, tag, dt_name)
        eval_arg = str(val)
      arg_specs[idx] = ArgSpec(val, "scalar", eval_arg, None, dt_name)
  return arg_specs


def parse_grid(grid_str: str) -> tuple:
  raw_parts = grid_str.split(",")
  if not raw_parts or len(raw_parts) > 3 or any(not x.strip() for x in raw_parts):
    raise ValueError(f"Invalid --grid {grid_str!r}; expected 1 to 3 positive integers")
  parts = [_parse_strict_int(x) for x in raw_parts]
  if any(p <= 0 for p in parts):
    raise ValueError(f"Invalid --grid {grid_str!r}; dimensions must be > 0")
  while len(parts) < 3:
    parts.append(1)
  return tuple(parts)


def compile_ir(path: str, profile: str, stage: str, num_warps: int, num_stages: int):
  if not os.path.isfile(path):
    raise FileNotFoundError(f"Input IR file not found: {path}")
  triton, GPUTarget = _import_triton()
  target = resolve_target(profile, GPUTarget)
  ext = os.path.splitext(path)[1]
  tmp_path = None
  src_path = path
  try:
    if ext not in (".ttir", ".ttgir", ".llir", ".ptx"):
      with open(path) as f:
        txt = f.read()
      with tempfile.NamedTemporaryFile("w", suffix=f".{stage}", delete=False) as tf:
        tmp_path = tf.name
        tf.write(txt)
      src_path = tmp_path
    return triton.compile(
      src_path, target=target, options={"num_warps": num_warps, "num_stages": num_stages}
    )
  finally:
    if tmp_path and os.path.exists(tmp_path):
      os.remove(tmp_path)


def execute_ir(
  path: str, arg_specs: dict, grid: tuple, profile: str, stage: str, num_warps: int, num_stages: int
):
  _validate_profile(profile, require_cuda=True)
  compiled = compile_ir(path, profile, stage, num_warps, num_stages)
  CudaBuf.init_cuda()
  ordered_idxs = sorted(arg_specs.keys())
  runtime_args = []
  bufs = {}
  for idx in ordered_idxs:
    val, kind, _, base, _ = arg_specs[idx]
    if kind in ("buf", "evalbuf"):
      cb = CudaBuf(val)
      bufs[idx] = (cb, base)
      runtime_args.append(cb)
    else:
      runtime_args.append(val)
  compiled[grid](*runtime_args)
  CudaBuf.sync()
  return {idx: (cb.numpy(), base) for idx, (cb, base) in bufs.items()}, getattr(
    compiled, "name", ""
  )


def compare_with_eval(
  eval_bin: str, path: str, arg_specs: dict, gpu_bufs: dict, func_name: str = ""
) -> int:
  """Return 0 on bit-exact match (with IEEE NaN equivalence on written floats), 1 on mismatch, 2 on eval error."""
  cmd = [eval_bin, "--eval", "--dump-mem"]
  if func_name:
    cmd.append(f"--func={func_name}")
  for idx in sorted(arg_specs.keys()):
    val, kind, eval_arg, base, dt_name = arg_specs[idx]
    cmd.append(f"--arg={idx}={eval_arg}")
    if kind == "buf" or (kind == "evalbuf" and dt_name == "i1"):
      raw = val.tobytes()
      if raw:
        cmd.append(f"--mem=0x{base:x}={raw.hex()}")
  cmd.append(path)
  p = subprocess.run(cmd, capture_output=True, text=True)
  if p.returncode != 0:
    print(f"EVAL_COMPARE_ERROR (rc={p.returncode}):\n{p.stdout}{p.stderr}", file=sys.stderr)
    return 2
  eval_mem = {}
  for line in p.stdout.splitlines():
    m = re.match(r"^\s*mem\[0x([0-9a-fA-F]+)\]\s*=\s*(\S+)$", line)
    if m:
      addr = int(m.group(1), 16)
      eval_mem[addr] = None if m.group(2) == "poison" else int(m.group(2), 16)

  covered_ranges = []
  mismatches = 0

  def report_mismatch(msg: str) -> bool:
    nonlocal mismatches
    print(msg)
    mismatches += 1
    return mismatches >= 8

  for idx, (arr, base) in gpu_bufs.items():
    init_arr, _, _, _, dt_name = arg_specs[idx]
    gpu_bytes = arr.tobytes()
    init_bytes = init_arr.tobytes()
    covered_ranges.append((base, base + len(gpu_bytes)))
    if _is_float_dtype(dt_name):
      esz = arr.itemsize
      for off in range(0, len(gpu_bytes), esz):
        written = any((base + off + k) in eval_mem for k in range(esz))
        eval_elem = bytearray(esz)
        any_poison = False
        for k in range(esz):
          addr = base + off + k
          if addr in eval_mem:
            eb = eval_mem[addr]
            if eb is None:
              any_poison = True
              break
            eval_elem[k] = eb
          else:
            eval_elem[k] = init_bytes[off + k]
        gpu_raw = int.from_bytes(gpu_bytes[off : off + esz], "little")
        if any_poison:
          if report_mismatch(
            f"MISMATCH buf[{idx}]+{off} (0x{base + off:x}): gpu=0x{gpu_raw:x} eval=poison"
          ):
            return 1
        else:
          eval_raw = int.from_bytes(eval_elem, "little")
          if not _raw_elems_equal(gpu_raw, eval_raw, dt_name, allow_nan_equiv=written):
            tag = "MISMATCH " if written else "MISMATCH unwritten "
            if report_mismatch(
              f"{tag}buf[{idx}]+{off} (0x{base + off:x}): gpu=0x{gpu_raw:x} eval=0x{eval_raw:x}"
            ):
              return 1
    else:
      for off, gb in enumerate(gpu_bytes):
        addr = base + off
        if addr in eval_mem:
          eb = eval_mem[addr]
          if eb is None or eb != gb:
            eb_s = "poison" if eb is None else f"0x{eb:02x}"
            if report_mismatch(
              f"MISMATCH buf[{idx}]+{off} (0x{addr:x}): gpu=0x{gb:02x} eval={eb_s}"
            ):
              return 1
        elif gb != init_bytes[off]:
          if report_mismatch(
            f"MISMATCH unwritten buf[{idx}]+{off} (0x{addr:x}): "
            f"gpu=0x{gb:02x} expected_init=0x{init_bytes[off]:02x}"
          ):
            return 1

  for addr, eb in sorted(eval_mem.items()):
    if not any(lo <= addr < hi for lo, hi in covered_ranges):
      eb_s = "poison" if eb is None else f"0x{eb:02x}"
      if report_mismatch(f"MISMATCH eval wrote OOB addr 0x{addr:x}: eval={eb_s}"):
        return 1
  return 0 if mismatches == 0 else 1


def _run(ns, ap) -> int:
  if ns.list_profiles:
    for k, (be, arch, w) in PROFILES.items():
      print(f"{k}: backend={be} arch={arch} warp_size={w}")
    return 0

  if ns.check_gpu:
    det = detect_cuda_arch()
    if det is None:
      return 1
    try:
      _np()
      _import_triton()
    except Exception:
      return 1
    print(f"cuda:sm{det[0]} ({det[1]})")
    return 0

  if not ns.inputs:
    ap.error("missing input IR file(s)")

  if ns.compile_only:
    if ns.diff or ns.compare_eval:
      raise ValueError("cannot combine --compile-only with --diff or --compare-eval")
    if len(ns.inputs) != 1:
      raise ValueError("--compile-only expects exactly 1 input IR file")
    c = compile_ir(ns.inputs[0], ns.profile, ns.stage, ns.num_warps, ns.num_stages)
    print(f"COMPILED profile={ns.profile} stages={','.join(c.asm.keys())}")
    return 0

  if ns.diff and ns.compare_eval:
    raise ValueError("cannot combine --diff with --compare-eval")
  if ns.diff and len(ns.inputs) != 2:
    raise ValueError("--diff requires exactly 2 input IR files")
  if not ns.diff and len(ns.inputs) != 1:
    raise ValueError("expected exactly 1 input IR file (use --diff for 2 files)")

  grid = parse_grid(ns.grid)
  if ns.compare_eval and grid != (1, 1, 1):
    raise ValueError("--compare-eval only supports single-CTA --grid=1,1,1")
  arg_specs = parse_all_args(ns.arg)

  if ns.diff:
    try:
      b0, _ = execute_ir(
        ns.inputs[0], arg_specs, grid, ns.profile, ns.stage, ns.num_warps, ns.num_stages
      )
      err0 = None
    except CudaRuntimeError as e:
      b0, err0 = None, e
    if err0 is not None:
      print(f"GPU_PRE_ERROR: pre={err0}", file=sys.stderr)
      return 2
    try:
      b1, _ = execute_ir(
        ns.inputs[1], arg_specs, grid, ns.profile, ns.stage, ns.num_warps, ns.num_stages
      )
    except CudaRuntimeError as err1:
      print(f"GPU_DIFF: pre=OK != post={err1}")
      sys.stdout.flush()
      return 1
    diff = False
    for idx in sorted(b0.keys()):
      a0, a1 = b0[idx][0], b1[idx][0]
      dt_name = arg_specs[idx][4]
      if not _buffers_equal(a0, a1, dt_name):
        print(f"GPU_DIFF buf[{idx}]: pre={a0.tolist()} != post={a1.tolist()}")
        diff = True
    if not diff:
      print("GPU_MATCH: all output buffers identical")
    return 1 if diff else 0

  bufs, kernel_name = execute_ir(
    ns.inputs[0], arg_specs, grid, ns.profile, ns.stage, ns.num_warps, ns.num_stages
  )
  for idx in sorted(bufs.keys()):
    print(f"buf[{idx}] = {bufs[idx][0].tolist()}")

  if ns.compare_eval:
    rc = compare_with_eval(ns.compare_eval, ns.inputs[0], arg_specs, bufs, kernel_name)
    if rc == 0:
      print("ORACLE_MATCH: GPU output matches veriton-eval bit-for-bit")
    return rc
  return 0


def main():
  ap = argparse.ArgumentParser(description="Minimal Triton MLIR execution & profile oracle")
  ap.add_argument("inputs", nargs="*", help="Input .ttir/.ttgir/.llir/.mlir file(s)")
  ap.add_argument(
    "--profile", default="auto", help="Target profile (auto, sm75, sm80, sm90, sm100, gfx942, ...)"
  )
  ap.add_argument(
    "--stage", default="ttir", choices=["ttir", "ttgir", "llir"], help="IR stage for .mlir inputs"
  )
  ap.add_argument("--grid", default="1,1,1", help="Launch grid X[,Y[,Z]]")
  ap.add_argument("--num-warps", type=int, default=4)
  ap.add_argument("--num-stages", type=int, default=2)
  ap.add_argument(
    "--arg",
    action="append",
    default=[],
    help="Typed arg: <idx>=<dtype>:<val> | <idx>=buf:<dtype>:<n|v0,v1|[v0,...]> | <idx>=evalbuf:<dtype>:<n>",
  )
  ap.add_argument(
    "--compile-only", action="store_true", help="Compile for --profile without executing on GPU"
  )
  ap.add_argument(
    "--diff", action="store_true", help="Differentially run two IR files on GPU and compare outputs"
  )
  ap.add_argument(
    "--compare-eval",
    default="",
    help="Path to veriton-eval binary for 3-way GPU vs eval byte check",
  )
  ap.add_argument(
    "--check-gpu", action="store_true", help="Exit 0 if Triton + CUDA GPU is available"
  )
  ap.add_argument(
    "--list-profiles", action="store_true", help="Print built-in target profiles and exit"
  )
  ns = ap.parse_args()
  try:
    return _run(ns, ap)
  except Exception as exc:
    print(f"TRITON_EXEC_ERROR: {exc}", file=sys.stderr)
    return 2


if __name__ == "__main__":
  sys.exit(main())
