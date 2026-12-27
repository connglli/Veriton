#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
export VERITON_BUILD_DIR="${VERITON_BUILD_DIR:-${ROOT}/build}"

LIT_BIN="${LIT_BIN:-}"
if [[ -z "${LIT_BIN}" ]]; then
  if command -v lit >/dev/null 2>&1; then
    LIT_BIN="$(command -v lit)"
  elif command -v llvm-lit >/dev/null 2>&1; then
    LIT_BIN="$(command -v llvm-lit)"
  fi
fi

if [[ -z "${LIT_BIN}" ]]; then
  echo "error: 'lit' not found. Install lit (e.g. 'pip install lit') or set LIT_BIN=/path/to/lit." >&2
  exit 1
fi

exec "${LIT_BIN}" -v -j "${VERITON_TEST_JOBS:-1}" "${ROOT}/tests" "$@"
