# Veriton

> [!WARNING]
> This is a just-for-fun project to test Gemini's ability to build translation validation tools for Triton. Triton's semantics are underspecified, and Gemini makes many assumptions about them, so use it at your own risk. Every single line (except lines of this block) is written by Gemini 4 Neon.

**Veriton** is a formal translation validator, symbolic executor, and concrete evaluator for [OpenAI Triton](https://github.com/triton-lang/triton) MLIR programs. It ships four command-line tools under `build/`:

- **`veriton-tv`** — Z3 SMT translation validator for Triton MLIR passes and soundness checker for Triton's `ModuleAxisInfoAnalysis`.
- **`veriton-exec`** — Z3 SMT symbolic single-function executor (akin to `alive-exec`) for checking UB reachability, always-UB functions, and poison returns with concrete witnesses.
- **`veriton-eval`** — Zero-Z3 concrete MLIR interpreter and differential evaluator for replaying counterexamples and checking pass transformations on concrete inputs.
- **`triton-exec`** — Thin Veriton-free Triton compiler and GPU execution oracle (`tools/triton_exec.py`, installed into `build/triton-exec`) for multi-profile compilation checks, pre/post-pass differential execution, and cross-checking against `veriton-eval`.

## Scope

**Semantics**. Veriton models single-CTA sequential semantics with intra-CTA asynchronous execution (`cp.async`, mbarriers, TMA, WGMMA, and async TCGen5), Alive2-style poison/UB refinement, and bit-exact IEEE-754 + OCP FP8 (`f8E4M3FN`, `f8E5M2`) arithmetic. Multi-CTA cluster barriers, `ttg.warp_specialize`, non-IEEE fast-math/TF32 dot approximations, and raw LLVM/NVVM/ROCDL dialects are currently unsupported (conservative `UNKNOWN` or error).

**Supported operations**. Run `veriton-tv --list-ops` or see [DOCUMENT.md](DOCUMENT.md) for the complete reference of supported operators across Triton (`tt`, including tensor descriptors/TMA load/store/gather/scatter, atomics, volatile loads, `clmul`, and intra-module `tt.call`), TritonGPU (`ttg`), Gluon (`gluon`), NVIDIA Hopper/Blackwell (`ttng`, including mbarriers, TMA async copies, WGMMA, TMEM, and async TCGen5 MMA/commits), AMDGPU buffer (`amdg`), and standard MLIR (`arith`, `math`, `ub`, `scf`, `cf`, `func`, `llvm.intr.assume`).

**Memory model**. See [MEMORY.md](MEMORY.md) for Veriton's memory modeling for Triton.

## Building

### Prerequisites

- A C++20 compiler (`clang++` or `g++`), CMake >= 3.20, Ninja, and `lld`
- An existing Triton C++ build (with `triton-opt` built)
- Z3 >= 4.12 (headers and `libz3`)

### Export Triton Link Metadata

Provide a `triton_link.cmake` file describing your Triton build's include paths, compile definitions, object files, and MLIR/LLVM libraries via `-DTRITON_LINK_CMAKE=...`. It must define:

- `TRITON_TOOL_INCLUDE_DIRS`
- `TRITON_TOOL_DEFINES`
- `TRITON_TOOL_OBJECTS`
- `TRITON_TOOL_LINK_LIBS`

### Configure & Build

```bash
cmake -S . -B build -G Ninja \
  -DTRITON_LINK_CMAKE=/path/to/triton_link.cmake \
  -DZ3_INCLUDE_DIR=/path/to/z3/include \
  -DZ3_LIBRARY=/path/to/libz3.so
cmake --build build -j 4
```

If `Z3_INCLUDE_DIR` and `Z3_LIBRARY` are already set in `triton_link.cmake` or installed in standard system paths, those two `-D` flags can be omitted.

## Usage

Run `build/veriton-tv -h`, `build/veriton-exec -h`, `build/veriton-eval -h`, or `build/triton-exec -h` to list tool options (MLIR/LLVM internal flags are hidden by default and available via `--help-hidden`).

```bash
# 1. Translation validation & AxisInfo soundness (veriton-tv)
./build/veriton-tv kernel.mlir                         # default Triton TTIR pipeline
./build/veriton-tv --passes="triton-combine" kernel.mlir
./build/veriton-tv src.mlir tgt.mlir
./build/veriton-tv --src-unroll=4 --tgt-unroll=8 pair.srctgt.mlir
./build/veriton-tv --concrete-precheck --smt-stats --json pair.srctgt.mlir
./build/veriton-tv --smt-dump --cex-full pair.srctgt.mlir
./build/veriton-tv --check-axis-info kernel.mlir
./build/veriton-tv --list-ops

# 2. Symbolic single-function execution in Z3 (veriton-exec)
./build/veriton-exec kernel.mlir
./build/veriton-exec --check-ub --check-poison --cex-full --func=my_kernel kernel.mlir
./build/veriton-exec --arg=0=10 kernel.mlir

# 3. Concrete zero-Z3 counterexample replay & evaluation (veriton-eval)
./build/veriton-eval --arg=0=#x7fffffff pair.srctgt.mlir
./build/veriton-eval --passes="triton-licm" --arg=0=#x00000001 kernel.mlir
./build/veriton-eval --check-axis-info --arg=0=#x7fffffff kernel.mlir
./build/veriton-eval --eval --cex-full --arg=0=2.5 kernel.mlir
./build/veriton-eval --eval --dump-mem --arg=0=0x10000 --mem=0x10000=01000000 --program-id=0 --num-programs=1 kernel.mlir

# 4. Veriton-free Triton GPU & multi-profile oracle (build/triton-exec)
./build/triton-exec --list-profiles
./build/triton-exec --compile-only --profile=sm90 kernel.ttir
./build/triton-exec --diff pre.ttgir post.ttgir --arg=0=buf:i32:8 --arg=1=i32:7
./build/triton-exec --compare-eval=./build/veriton-eval --arg=0=evalbuf:i32:8 kernel.ttir
```

### Exit Codes

- `veriton-tv`: `0` = verified correct, `1` = counterexample / verifier failure found, `2` = error, unsupported IR, or Z3 unknown.
- `veriton-exec`: `0` = completed cleanly, `1` = always-UB (or reachable UB/poison when `--check-ub` / `--check-poison` is set), `2` = error, unsupported IR, or Z3 unknown.
- `veriton-eval`: `0` = equal / concrete check passed, `1` = concrete mismatch / UB / AxisInfo violation confirmed, `2` = error, unsupported IR, approximation, or unroll bound hit, `3` = source (or `--check-axis-info` target) triggered UB on supplied inputs.
- `triton-exec`: `0` = ran/compiled cleanly (or `--diff` / `--compare-eval` outputs match bit-for-bit across written and unwritten buffer bytes, or `--check-gpu` succeeded), `1` = output mismatch detected (or `--check-gpu` unavailable), `2` = CLI or runtime error.

## Web Playground

The `web/` directory builds a static WebAssembly playground running `veriton-tv`, `veriton-exec`, and `veriton-eval` locally in the browser:

```bash
./web/build.sh --jobs 4
python3 -m http.server 8000 --directory web/dist
```

## Testing

Veriton uses LLVM's `lit` test runner (`pip install lit`):

```bash
./tests/run_tests.sh
# or directly with lit:
VERITON_BUILD_DIR=./build lit -v tests
# or via CMake (when `lit` is on PATH):
cmake --build build --target check-veriton
```
