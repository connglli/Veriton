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

HAS_PATH=0
AFTER_DD=0
SKIP_NEXT=0
for arg in "$@"; do
  if [[ "${SKIP_NEXT}" -eq 1 ]]; then
    SKIP_NEXT=0
    continue
  fi
  if [[ "${AFTER_DD}" -eq 1 ]]; then
    HAS_PATH=1
    break
  fi
  if [[ "${arg}" == "--" ]]; then
    AFTER_DD=1
    continue
  fi
  case "${arg}" in
    -j | --workers | -D | --param | -o | --output | --filter | --filter-out | \
      --xunit-xml-output | --timeout | --max-failures | --max-time | --order | --path)
      SKIP_NEXT=1
      continue
      ;;
  esac
  if [[ "${arg}" != -* && -e "${arg}" ]]; then
    HAS_PATH=1
    break
  fi
done

if [[ "${HAS_PATH}" -eq 1 ]]; then
  exec "${LIT_BIN}" -v -j "${VERITON_TEST_JOBS:-1}" "$@"
else
  exec "${LIT_BIN}" -v -j "${VERITON_TEST_JOBS:-1}" "${ROOT}/tests" "$@"
fi
