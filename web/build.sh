#!/usr/bin/env bash
set -euo pipefail

WEB_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"

for arg in "$@"; do
  if [[ "$arg" == -h || "$arg" == --help ]]; then
    echo "Usage: $0 [--jobs N]"
    echo "Cross-compile Veriton to WebAssembly, verify with Node probes, and bundle web/dist/."
    echo ""
    echo "Serve locally after building:"
    echo "  python3 -m http.server 8000 --directory web/dist"
    exit 0
  fi
done

for tool in python3 node bun git cmake ninja; do
  if ! command -v "$tool" >/dev/null 2>&1; then
    echo "Missing build tool: $tool" >&2
    exit 1
  fi
done

"$WEB_ROOT/scripts/build-tools.sh" "$@"
node "$WEB_ROOT/scripts/probe.mjs"
bun test "$WEB_ROOT/test/args.test.ts"
exec bun "$WEB_ROOT/scripts/bundle-site.ts"
