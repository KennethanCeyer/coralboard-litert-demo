#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
exec "$ROOT/noble-sysroot/usr/lib/x86_64-linux-gnu/ld-linux-x86-64.so.2" \
  --library-path "$ROOT/noble-sysroot/usr/lib/x86_64-linux-gnu:$ROOT/.venv/lib/python3.12/site-packages/iree/compiler/_mlir_libs" \
  "$ROOT/.venv/lib/python3.12/site-packages/torq/_compiler_libs/torq-compile" "$@"
