"""LLVM lit configuration for Veriton (portable, zero hardcoded machine paths)."""

import os
import shlex
import shutil
import subprocess
import sys

tests_dir = os.path.dirname(os.path.abspath(__file__))
repo_root = os.path.dirname(tests_dir)
sys.path.insert(0, tests_dir)

from veriton_lit import VeritonTestFormat

build_dir = os.environ.get(
  "VERITON_BUILD_DIR",
  getattr(config, "veriton_build_dir", os.path.join(repo_root, "build")),
)

veriton_tv = os.path.join(build_dir, "veriton-tv")
veriton_exec = os.path.join(build_dir, "veriton-exec")
veriton_eval = os.path.join(build_dir, "veriton-eval")
triton_exec_bin = os.path.join(build_dir, "triton-exec")
if not os.path.exists(triton_exec_bin):
  triton_exec_bin = os.path.join(repo_root, "tools", "triton_exec.py")

filecheck = os.environ.get("FILECHECK", getattr(config, "filecheck_exe", ""))
if not filecheck:
  filecheck = shutil.which("FileCheck") or ""

config.name = "Veriton"
config.test_format = VeritonTestFormat(
  veriton_tv=veriton_tv, veriton_exec=veriton_exec, veriton_eval=veriton_eval
)
config.suffixes = [".mlir", ".test"]
config.excludes = ["lit.cfg.py", "veriton_lit.py", "run_tests.sh"]
config.test_source_root = tests_dir
config.test_exec_root = os.path.join(build_dir, "test-output")

config.substitutions.append(("%python", shlex.quote(sys.executable)))
config.substitutions.append(("%veriton-tv", shlex.quote(veriton_tv)))
config.substitutions.append(("%veriton-exec", shlex.quote(veriton_exec)))
config.substitutions.append(("%veriton-eval", shlex.quote(veriton_eval)))
config.substitutions.append(
  ("%triton-exec", f"{shlex.quote(sys.executable)} {shlex.quote(triton_exec_bin)}")
)
if filecheck:
  config.substitutions.append(("%FileCheck", shlex.quote(filecheck)))
  config.available_features.add("filecheck")

# Probe optional Triton Python & CUDA GPU availability for oracle tests.
try:
  _triton_ok = (
    subprocess.run(
      [sys.executable, "-c", "import triton; assert hasattr(triton, 'compile')"],
      cwd=repo_root,
      stdout=subprocess.DEVNULL,
      stderr=subprocess.DEVNULL,
      timeout=15,
    ).returncode
    == 0
  )
except Exception:
  _triton_ok = False
if _triton_ok:
  config.available_features.add("triton-python")
  try:
    _gpu_ok = (
      subprocess.run(
        [sys.executable, triton_exec_bin, "--check-gpu"],
        cwd=repo_root,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        timeout=15,
      ).returncode
      == 0
    )
  except Exception:
    _gpu_ok = False
  if _gpu_ok:
    config.available_features.add("triton-gpu")
