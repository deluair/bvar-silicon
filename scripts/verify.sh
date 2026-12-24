#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

echo "=== Gate 1/6: Build raw ARM64+NEON, matched scalar C, and matched NEON-intrinsics C binaries ==="
mkdir -p dist
python3 silicon/build_bvar.py
clang -O3 -mcpu=native -fno-fast-math -Wall -Wextra -Werror -o dist/bvar_c baselines/c/bvar_c.c -lm
clang -O3 -mcpu=native -fno-fast-math -Wall -Wextra -Werror -o dist/bvar_c_simd baselines/c/bvar_c_simd.c -lm

echo "=== Gate 2/6: Ruff lint & static check ==="
uvx ruff check silicon scripts tests

echo "=== Gate 3/6: Binary hygiene (<=64 KiB, nm -u empty, codesign -vvv, NEON, reg-31, manifest, zero-leak) ==="
uv run --with pytest pytest -q tests/test_binary_hygiene.py

echo "=== Gate 4/6: Exact FP64 Parity Class A (SciPy, C, NEON-C), Class C MC & adversarial safety guards ==="
PYTHONPATH="$ROOT" uv run --with pytest --with numpy --with scipy pytest -q tests/test_parity.py

echo "=== Gate 5/6: Read-only primary-source FRED manifest & publication asset integrity ==="
test -f .gitattributes
test -f data/manifest.json
test -f data/us_macro_bvar.csv
test -f data/bvar_input.bin
test -f data/benchmark_results.json
test -f assets/header.jpg
test -f assets/bvar_benchmark.png
python3 - <<'PY'
import hashlib, json, pathlib
root = pathlib.Path(".")
m = json.loads((root / "data/manifest.json").read_text(encoding="utf-8"))
for sid, info in m["sources"].items():
    p = root / info["raw_file"]
    assert hashlib.sha256(p.read_bytes()).hexdigest() == info["sha256"], f"Raw SHA mismatch for {sid}"
for key in ("csv", "binary"):
    info = m["outputs"][key]
    p = root / info["path"]
    assert hashlib.sha256(p.read_bytes()).hexdigest() == info["sha256"], f"Output SHA mismatch for {key}"
print(f"Manifest verified: {len(m['sources'])} raw FRED CSVs + clean LF CSV + binary input SHA-256 exact.")
PY

echo "=== Gate 6/6: Zero billable GitHub Actions check ==="
if [ -d .github/workflows ] && [ -n "$(ls -A .github/workflows 2>/dev/null)" ]; then
  echo "FAIL: .github/workflows must be empty (local CI only)"
  exit 1
fi
if [ -x "$HOME/dotfiles/bin/gh-actions-cost-guard" ]; then
  "$HOME/dotfiles/bin/gh-actions-cost-guard" "$ROOT"
else
  echo "BILLABLE: none (no .github/workflows present)"
fi

echo "ALL 6 GATES PASSED."
