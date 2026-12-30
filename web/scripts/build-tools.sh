#!/usr/bin/env bash
# Cross-compile pinned LLVM/MLIR, Triton, Z3, and Veriton to WebAssembly inside web/build/.
set -euo pipefail

WEB_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
PROJECT_ROOT="$(cd -- "$WEB_ROOT/.." && pwd)"
BUILD_ROOT="$WEB_ROOT/build"

EMSDK_VERSION=4.0.23
Z3_TAG="z3-4.15.8"
Z3_PIN="f80414f4bbd6e367f759655469fb384751fa2d20"
TRITON_PIN="7b35e54aea340b84b74a02c2cbf010e385bea89e"

jobs=4

usage() {
  echo "Usage: $0 [--jobs N]"
  echo "Cross-compile LLVM/MLIR, Triton dialects/passes, Z3, and Veriton to WebAssembly."
  echo ""
  echo "Optional environment overrides for reusing local checkouts/caches:"
  echo "  VERITON_WEB_EMSDK           Existing activated emsdk directory"
  echo "  VERITON_WEB_TRITON_SRC      Existing triton git checkout at pinned revision"
  echo "  VERITON_WEB_LLVM_SRC        Existing llvm-project checkout at pinned revision"
  echo "  VERITON_WEB_Z3_SRC          Existing z3 checkout at pinned revision"
  echo "  VERITON_WEB_NATIVE_LLVM_BIN Directory with native llvm-tblgen/mlir-tblgen"
}

die() {
  echo "error: $*" >&2
  exit 1
}

run() {
  printf '+ '
  printf '%q ' "$@"
  printf '\n'
  "$@"
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    -h | --help)
      usage
      exit 0
      ;;
    --jobs)
      [[ $# -ge 2 ]] || die "--jobs requires a positive integer"
      jobs=$2
      shift 2
      ;;
    --jobs=*)
      jobs=${1#*=}
      shift
      ;;
    *)
      die "Unknown argument: $1"
      ;;
  esac
done

[[ "$jobs" =~ ^[0-9]+$ && "$jobs" =~ [1-9] ]] || die "--jobs must be a positive integer"

mkdir -p "$BUILD_ROOT"

require_revision() {
  local source=$1 revision=$2 actual expected
  actual=$(git -C "$source" rev-parse HEAD)
  expected=$(git -C "$source" rev-parse "$revision^{commit}")
  [[ "$actual" == "$expected" ]] || die "$source: expected $expected, found $actual"
}

apply_port_patch() {
  local source=$1 patch=$2
  if git -C "$source" apply --unidiff-zero --reverse --check "$patch" >/dev/null 2>&1; then
    return
  fi
  run git -C "$source" apply --unidiff-zero --check "$patch"
  run git -C "$source" apply --unidiff-zero "$patch"
}

# 1. Emscripten SDK
if [[ -n "${VERITON_WEB_EMSDK:-}" ]]; then
  sdk="$VERITON_WEB_EMSDK"
  [[ -x "$sdk/upstream/emscripten/emcmake" ]] || die "Invalid VERITON_WEB_EMSDK: $sdk"
else
  sdk="$BUILD_ROOT/emsdk"
  if [[ ! -e "$sdk" ]]; then
    run git clone --depth 1 --branch "$EMSDK_VERSION" \
      https://github.com/emscripten-core/emsdk.git "$sdk"
  fi
  if [[ ! -x "$sdk/upstream/emscripten/emcmake" ]]; then
    run "$sdk/emsdk" install "$EMSDK_VERSION"
    run "$sdk/emsdk" activate "$EMSDK_VERSION"
  fi
fi

export EM_CONFIG="$sdk/.emscripten"
export EM_CACHE="$sdk/upstream/emscripten/cache"
emcmake="$sdk/upstream/emscripten/emcmake"

# 2. Isolated Triton checkout (never mutates a user's native checkout)
triton_src="$BUILD_ROOT/triton-src"
triton_stamp="$triton_src/.veriton-stamp"
if [[ ! -f "$triton_stamp" || "$(cat "$triton_stamp")" != "$TRITON_PIN" ]]; then
  if [[ -d "$triton_src/.git" ]] && [[ "$(git -C "$triton_src" rev-parse HEAD 2>/dev/null || true)" == "$TRITON_PIN" ]]; then
    printf '%s\n' "$TRITON_PIN" >"$triton_stamp"
  else
    rm -rf "$triton_src"
    if [[ -n "${VERITON_WEB_TRITON_SRC:-}" ]]; then
      run git clone --shared "$VERITON_WEB_TRITON_SRC" "$triton_src"
      run git -C "$triton_src" checkout --detach "$TRITON_PIN"
    else
      run git init "$triton_src"
      run git -C "$triton_src" remote add origin https://github.com/triton-lang/triton.git
      run git -C "$triton_src" fetch --depth 1 origin "$TRITON_PIN"
      run git -C "$triton_src" checkout FETCH_HEAD
    fi
    printf '%s\n' "$TRITON_PIN" >"$triton_stamp"
  fi
fi
require_revision "$triton_src" "$TRITON_PIN"
apply_port_patch "$triton_src" "$WEB_ROOT/patches/triton.patch"

llvm_pin="$(python3 -c 'import json, sys; print(json.load(open(sys.argv[1]))["llvm_hash"])' \
  "$triton_src/cmake/llvm-info.json")"
[[ "$llvm_pin" =~ ^[0-9a-f]{40}$ ]] || die "Failed to parse llvm_hash from triton/cmake/llvm-info.json"

# 3. Sparse LLVM + MLIR checkout at Triton's pinned commit
if [[ -n "${VERITON_WEB_LLVM_SRC:-}" ]]; then
  llvm_src="$VERITON_WEB_LLVM_SRC"
  require_revision "$llvm_src" "$llvm_pin"
else
  llvm_src="$BUILD_ROOT/llvm-src"
  llvm_stamp="$llvm_src/.veriton-stamp"
  if [[ ! -f "$llvm_stamp" || "$(cat "$llvm_stamp")" != "$llvm_pin" ]]; then
    if [[ -d "$llvm_src/.git" ]] && [[ "$(git -C "$llvm_src" rev-parse HEAD 2>/dev/null || true)" == "$llvm_pin" ]]; then
      printf '%s\n' "$llvm_pin" >"$llvm_stamp"
    else
      rm -rf "$llvm_src"
      run git init "$llvm_src"
      run git -C "$llvm_src" remote add origin https://github.com/llvm/llvm-project.git
      run git -C "$llvm_src" sparse-checkout init --cone
      run git -C "$llvm_src" sparse-checkout set cmake llvm mlir third-party libc
      run git -C "$llvm_src" fetch --depth 1 --filter=blob:none origin "$llvm_pin"
      run git -C "$llvm_src" checkout FETCH_HEAD
      printf '%s\n' "$llvm_pin" >"$llvm_stamp"
    fi
  fi
  require_revision "$llvm_src" "$llvm_pin"
fi

# 4. Native host TableGen tools (llvm-tblgen, mlir-tblgen, mlir-pdll, mlir-src-sharder)
native_llvm_bin="${VERITON_WEB_NATIVE_LLVM_BIN:-}"
if [[ -n "$native_llvm_bin" ]]; then
  [[ -d "$native_llvm_bin" ]] || die "Invalid VERITON_WEB_NATIVE_LLVM_BIN: $native_llvm_bin"
  native_llvm_bin="$(cd -- "$native_llvm_bin" && pwd)"
fi
native_build="$BUILD_ROOT/llvm-native"
native_stamp="$native_build/.veriton-stamp"
if [[ -f "$native_build/build.ninja" && ! -f "$native_stamp" ]]; then
  printf '%s\n' "$llvm_pin" >"$native_stamp"
fi
if [[ -d "$native_build" && (! -f "$native_stamp" || "$(cat "$native_stamp")" != "$llvm_pin") ]]; then
  rm -rf "$native_build"
fi
native_tools=(llvm-tblgen mlir-tblgen)
if [[ -d "$llvm_src/mlir/tools/mlir-pdll" ]]; then
  native_tools+=(mlir-pdll)
fi
if [[ -d "$llvm_src/mlir/tools/mlir-src-sharder" ]]; then
  native_tools+=(mlir-src-sharder)
fi
if [[ -d "$llvm_src/mlir/tools/mlir-irdl-to-cpp" ]]; then
  native_tools+=(mlir-irdl-to-cpp)
fi

need_native=()
for t in "${native_tools[@]}"; do
  if [[ (-z "$native_llvm_bin" || ! -x "$native_llvm_bin/$t") && ! -x "$native_build/bin/$t" ]]; then
    need_native+=("$t")
  fi
done

if ((${#need_native[@]} > 0)); then
  if [[ ! -f "$native_build/build.ninja" ]]; then
    native_cmake_extra=()
    if command -v clang >/dev/null 2>&1 && command -v clang++ >/dev/null 2>&1; then
      native_cmake_extra+=(-DCMAKE_C_COMPILER=clang -DCMAKE_CXX_COMPILER=clang++)
    fi
    if command -v ld.lld >/dev/null 2>&1; then
      native_cmake_extra+=(-DLLVM_USE_LINKER=lld)
    fi
    run cmake -S "$llvm_src/llvm" -B "$native_build" -G Ninja \
      -DCMAKE_BUILD_TYPE=Release \
      -DLLVM_ENABLE_PROJECTS=mlir \
      -DLLVM_TARGETS_TO_BUILD= \
      -DLLVM_ENABLE_ASSERTIONS=OFF \
      -DLLVM_INCLUDE_TESTS=OFF -DLLVM_INCLUDE_BENCHMARKS=OFF -DLLVM_INCLUDE_EXAMPLES=OFF \
      -DMLIR_INCLUDE_TESTS=OFF -DMLIR_INCLUDE_INTEGRATION_TESTS=OFF \
      -DLLVM_ENABLE_ZLIB=OFF -DLLVM_ENABLE_ZSTD=OFF -DLLVM_ENABLE_LIBXML2=OFF \
      "${native_cmake_extra[@]}"
  fi
  run cmake --build "$native_build" --parallel "$jobs" --target "${need_native[@]}"
  printf '%s\n' "$llvm_pin" >"$native_stamp"
fi

# Collect a unified native tool directory so LLVM_NATIVE_TOOL_DIR resolves every host tool.
native_tool_dir="$BUILD_ROOT/native-tools"
mkdir -p "$native_tool_dir"
for t in "${native_tools[@]}" llvm-min-tblgen; do
  if [[ -x "$native_build/bin/$t" ]]; then
    ln -sf "$native_build/bin/$t" "$native_tool_dir/$t"
  elif [[ -n "$native_llvm_bin" && -x "$native_llvm_bin/$t" ]]; then
    ln -sf "$native_llvm_bin/$t" "$native_tool_dir/$t"
  fi
done

llvm_tblgen="$native_tool_dir/llvm-tblgen"
mlir_tblgen="$native_tool_dir/mlir-tblgen"

mlir_sharder_args=()
if [[ -x "$native_tool_dir/mlir-src-sharder" ]]; then
  mlir_sharder_args+=("-DMLIR_SRC_SHARDER_TABLEGEN=$native_tool_dir/mlir-src-sharder")
fi

# 5. Cross-compile Z3 (single-threaded + polling timer, no pthreads required)
if [[ -n "${VERITON_WEB_Z3_SRC:-}" ]]; then
  z3_src="$VERITON_WEB_Z3_SRC"
  require_revision "$z3_src" "$Z3_PIN"
else
  z3_src="$BUILD_ROOT/z3-src"
  z3_src_stamp="$z3_src/.veriton-stamp"
  if [[ ! -f "$z3_src_stamp" || "$(cat "$z3_src_stamp")" != "$Z3_PIN" ]]; then
    if [[ -d "$z3_src/.git" ]] && [[ "$(git -C "$z3_src" rev-parse HEAD 2>/dev/null || true)" == "$Z3_PIN" ]]; then
      printf '%s\n' "$Z3_PIN" >"$z3_src_stamp"
    else
      rm -rf "$z3_src"
      run git clone --depth 1 --branch "$Z3_TAG" https://github.com/Z3Prover/z3.git "$z3_src"
      printf '%s\n' "$Z3_PIN" >"$z3_src_stamp"
    fi
  fi
  require_revision "$z3_src" "$Z3_PIN"
fi

z3_build="$BUILD_ROOT/z3-wasm"
z3_build_stamp="$z3_build/.veriton-stamp"
z3_install="$BUILD_ROOT/z3-install"
z3_install_stamp="$z3_install/.veriton-stamp"
z3_install_key="${Z3_PIN}:${EMSDK_VERSION}"
if [[ -f "$z3_build/build.ninja" && ! -f "$z3_build_stamp" ]]; then
  printf '%s\n' "$z3_install_key" >"$z3_build_stamp"
fi
if [[ -f "$z3_install/lib/libz3.a" && ! -f "$z3_install_stamp" && -f "$z3_build/build.ninja" ]]; then
  printf '%s\n' "$z3_install_key" >"$z3_install_stamp"
fi
if [[ -d "$z3_build" && (! -f "$z3_build_stamp" || "$(cat "$z3_build_stamp")" != "$z3_install_key") ]]; then
  rm -rf "$z3_build" "$z3_install"
fi
if [[ ! -f "$z3_install/lib/libz3.a" || ! -f "$z3_install_stamp" || "$(cat "$z3_install_stamp")" != "$z3_install_key" ]]; then
  rm -rf "$z3_install"
  run "$emcmake" cmake -S "$z3_src" -B "$z3_build" -G Ninja \
    -DCMAKE_BUILD_TYPE=Release \
    -DZ3_BUILD_LIBZ3_SHARED=OFF \
    -DZ3_SINGLE_THREADED=ON \
    -DZ3_POLLING_TIMER=ON \
    -DZ3_BUILD_EXECUTABLE=OFF \
    -DZ3_BUILD_TEST_EXECUTABLES=OFF \
    -DZ3_INCLUDE_GIT_DESCRIBE=OFF \
    -DCMAKE_C_FLAGS="-Os -fexceptions" \
    -DCMAKE_CXX_FLAGS="-Os -fexceptions" \
    "-DCMAKE_INSTALL_PREFIX=$z3_install"
  run cmake --build "$z3_build" --parallel "$jobs" --target libz3
  run cmake --install "$z3_build"
  printf '%s\n' "$z3_install_key" >"$z3_build_stamp"
  printf '%s\n' "$z3_install_key" >"$z3_install_stamp"
fi

# 6. Cross-compile only the LLVM + MLIR libraries needed by Triton & Veriton
llvm_wasm="$BUILD_ROOT/llvm-wasm"
llvm_wasm_stamp="$llvm_wasm/.veriton-stamp"
llvm_wasm_key="${llvm_pin}:${EMSDK_VERSION}"
if [[ -f "$llvm_wasm/build.ninja" && ! -f "$llvm_wasm_stamp" ]]; then
  printf '%s\n' "$llvm_wasm_key" >"$llvm_wasm_stamp"
fi
if [[ -d "$llvm_wasm" && (! -f "$llvm_wasm_stamp" || "$(cat "$llvm_wasm_stamp")" != "$llvm_wasm_key") ]]; then
  rm -rf "$llvm_wasm"
fi
if [[ ! -f "$llvm_wasm/build.ninja" ]]; then
  run "$emcmake" cmake -S "$llvm_src/llvm" -B "$llvm_wasm" -G Ninja \
    -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_C_FLAGS="-Os" \
    -DCMAKE_CXX_FLAGS="-Os" \
    -DBUILD_SHARED_LIBS=OFF \
    -DLLVM_ENABLE_PROJECTS=mlir \
    -DLLVM_TARGETS_TO_BUILD= \
    -DLLVM_ENABLE_RTTI=OFF \
    -DLLVM_ENABLE_EH=OFF \
    -DLLVM_ENABLE_ASSERTIONS=OFF \
    -DLLVM_INCLUDE_TESTS=OFF -DLLVM_INCLUDE_BENCHMARKS=OFF -DLLVM_INCLUDE_EXAMPLES=OFF \
    -DLLVM_INCLUDE_TOOLS=ON -DLLVM_BUILD_TOOLS=OFF -DLLVM_BUILD_UTILS=OFF \
    -DMLIR_INCLUDE_TESTS=OFF -DMLIR_INCLUDE_INTEGRATION_TESTS=OFF \
    -DMLIR_ENABLE_EXECUTION_ENGINE=OFF -DMLIR_ENABLE_SPIRV_CPU_RUNNER=OFF \
    -DMLIR_ENABLE_BINDINGS_PYTHON=OFF \
    -DLLVM_ENABLE_THREADS=OFF \
    -DLLVM_ENABLE_ZLIB=OFF -DLLVM_ENABLE_ZSTD=OFF \
    -DLLVM_ENABLE_LIBXML2=OFF -DLLVM_ENABLE_LIBEDIT=OFF -DLLVM_ENABLE_CURL=OFF \
    -DLLVM_ENABLE_BACKTRACES=OFF \
    -DLLVM_HOST_TRIPLE=wasm32-unknown-emscripten \
    -DLLVM_DEFAULT_TARGET_TRIPLE=wasm32-unknown-emscripten \
    "-DLLVM_NATIVE_TOOL_DIR=$native_tool_dir" \
    "-DLLVM_TABLEGEN=$llvm_tblgen" \
    "-DMLIR_TABLEGEN=$mlir_tblgen" \
    "${mlir_sharder_args[@]}"
fi

mlir_targets=(
  LLVMCore
  LLVMSupport
  MLIRIR
  MLIRSupport
  MLIRParser
  MLIRPass
  MLIRAnalysis
  MLIRTransforms
  MLIRTransformUtils
  MLIRArithDialect
  MLIRArithTransforms
  MLIRArithToLLVM
  MLIRControlFlowDialect
  MLIRControlFlowToLLVM
  MLIRFuncDialect
  MLIRFuncInlinerExtension
  MLIRFuncTransforms
  MLIRGPUDialect
  MLIRGPUTransforms
  MLIRGPUToNVVMTransforms
  MLIRGPUToROCDLTransforms
  MLIRIndexDialect
  MLIRIndexToLLVM
  MLIRLLVMDialect
  MLIRLLVMCommonConversion
  MLIRMathDialect
  MLIRMathToLLVM
  MLIRNVVMDialect
  MLIRNVVMToLLVM
  MLIRROCDLDialect
  MLIRReconcileUnrealizedCasts
  MLIRSCFDialect
  MLIRSCFTransforms
  MLIRSCFToControlFlow
  MLIRUBDialect
  MLIRUBToLLVM
)
run cmake --build "$llvm_wasm" --parallel "$jobs" --target "${mlir_targets[@]}"
printf '%s\n' "$llvm_wasm_key" >"$llvm_wasm_stamp"

# 7. Cross-compile Triton MLIR dialects & transforms (no Python module, no codegen backends)
triton_wasm="$BUILD_ROOT/triton-wasm"
triton_wasm_stamp="$triton_wasm/.veriton-stamp"
triton_patch_hash="$(python3 -c 'import hashlib, sys; print(hashlib.sha256(open(sys.argv[1], "rb").read()).hexdigest())' "$WEB_ROOT/patches/triton.patch")"
triton_wasm_key="${TRITON_PIN}:${llvm_pin}:${EMSDK_VERSION}:${triton_patch_hash}"
if [[ -f "$triton_wasm/build.ninja" && ! -f "$triton_wasm_stamp" ]]; then
  printf '%s\n' "$triton_wasm_key" >"$triton_wasm_stamp"
fi
if [[ -d "$triton_wasm" && (! -f "$triton_wasm_stamp" || "$(cat "$triton_wasm_stamp")" != "$triton_wasm_key") ]]; then
  rm -rf "$triton_wasm"
fi
triton_cache="$BUILD_ROOT/triton-cache"
mkdir -p "$triton_cache"

if [[ ! -f "$triton_wasm/build.ninja" ]]; then
  run "$emcmake" cmake -S "$triton_src" -B "$triton_wasm" -G Ninja \
    -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_C_FLAGS="-Os" \
    -DCMAKE_CXX_FLAGS="-Os" \
    -DTRITON_BUILD_PYTHON_MODULE=OFF \
    -DTRITON_BUILD_PROTON=OFF \
    -DTRITON_BUILD_UT=OFF \
    -DTRITON_BUILD_WITH_CCACHE=OFF \
    -DTRITON_BUILD_NVIDIA_GSAN_RUNTIME=OFF \
    -DTRITON_BUILD_AMD_GSAN_RUNTIME=OFF \
    -DTRITON_CODEGEN_BACKENDS="nvidia;amd" \
    "-DTRITON_CACHE_PATH=$triton_cache" \
    "-DLLVM_SYSPATH=$llvm_wasm" \
    "-DLLVM_DIR=$llvm_wasm/lib/cmake/llvm" \
    "-DMLIR_DIR=$llvm_wasm/lib/cmake/mlir" \
    "-DLLVM_INCLUDE_DIRS=$llvm_src/llvm/include;$llvm_wasm/include" \
    "-DMLIR_INCLUDE_DIRS=$llvm_src/mlir/include;$llvm_wasm/tools/mlir/include" \
    "-DLLVM_TABLEGEN=$llvm_tblgen" \
    "-DMLIR_TABLEGEN=$mlir_tblgen" \
    "-DMLIR_TABLEGEN_EXE=$mlir_tblgen" \
    "${mlir_sharder_args[@]}"
fi

triton_targets=(
  TritonAnalysis
  TritonIR
  TritonTransforms
  TritonGPUIR
  TritonGPUTransforms
  TritonNvidiaGPUIR
  TritonNvidiaGPUTransforms
  TritonInstrumentIR
  TritonInstrumentTransforms
  GluonIR
  GluonTransforms
  TritonToTritonGPU
  TritonGPUToLLVM
  TritonInstrumentToLLVM
  TritonTools
  f2reduce
  NVGPUIR
  NVWSIR
  NVWSTransforms
  TritonNVIDIAGPUToLLVM
  NVHopperTransforms
  TritonAMDAnalysis
  TritonAMDGPUIR
  TritonAMDUtils
  TritonAMDMFMASchedule
  TritonAMDGPUToLLVM
  TritonAMDGPUDialectToLLVM
  TritonAMDGPUTransforms
)
run cmake --build "$triton_wasm" --parallel "$jobs" --target "${triton_targets[@]}"
printf '%s\n' "$triton_wasm_key" >"$triton_wasm_stamp"

# 8. Cross-compile multicall Veriton WebAssembly binary (veriton-tv / veriton-exec / veriton-eval)
veriton_wasm="$BUILD_ROOT/veriton-wasm"
run "$emcmake" cmake -S "$WEB_ROOT/cmake" -B "$veriton_wasm" -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  "-DVERITON_ROOT=$PROJECT_ROOT" \
  "-DTRITON_SRC_DIR=$triton_src" \
  "-DTRITON_BUILD_DIR=$triton_wasm" \
  "-DLLVM_DIR=$llvm_wasm/lib/cmake/llvm" \
  "-DMLIR_DIR=$llvm_wasm/lib/cmake/mlir" \
  "-DZ3_INCLUDE_DIR=$z3_install/include" \
  "-DZ3_LIBRARY=$z3_install/lib/libz3.a"

run cmake --build "$veriton_wasm" --parallel "$jobs" --target veriton
ls -lh "$veriton_wasm/bin/veriton.mjs" "$veriton_wasm/bin/veriton.wasm"
