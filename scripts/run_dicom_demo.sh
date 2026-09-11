#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
swift build -j "${SWIFT_JOBS:-2}"
BIN="$ROOT/.build/debug/ts-swift"
OUT="$(mktemp -d "${TMPDIR:-/tmp}/ts-swift-dicom-demo.XXXXXX")"
printf 'Synthetic data/model only; not clinical TotalSegmentator weights.\n' >&2
for FORMAT in nifti rtstruct dicom_seg; do
  EXT=dcm; [[ "$FORMAT" == nifti ]] && EXT=nii.gz
  # Demonstrates that native archive input and output do not start Python or unzip.
  PATH=/nonexistent "$BIN" segment \
    -i "$ROOT/examples/synthetic/dicom-input.zip" \
    -o "$OUT/segmentation_$FORMAT.$EXT" \
    --model "$ROOT/examples/synthetic/dicom-model" --task synthetic --ml \
    --output-type "$FORMAT"
done
printf '\nSynthetic outputs (host acceptance not validated): %s\n' "$OUT"
