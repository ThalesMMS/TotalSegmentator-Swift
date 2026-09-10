#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
swift build -j "${SWIFT_JOBS:-2}"
OUT="$(mktemp -d "${TMPDIR:-/tmp}/ts-swift-demo.XXXXXX")"
"$ROOT/.build/debug/ts-swift" segment \
  -i "$ROOT/examples/synthetic/input.nii.gz" \
  -o "$OUT/segmentation.nii.gz" \
  --model "$ROOT/examples/synthetic/model" --task synthetic --ml
printf '\nSynthetic demonstration output: %s\n' "$OUT"
