#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
CONFIGURATION="${TS_CONFIGURATION:-debug}"
if [[ "$CONFIGURATION" == "release" ]]; then
  swift build -c release -Xswiftc -no-whole-module-optimization -j "${SWIFT_JOBS:-2}"
else
  swift build -c debug -j "${SWIFT_JOBS:-2}"
fi
export TS_SWIFT_BIN="$ROOT/.build/$CONFIGURATION/ts-swift"
python tools/verify_upstream_copies.py
# The original source-tree-size check requires the ORIGINAL complete checkout.
# Do not count it as passing over absent source directories in this standalone package.
python -m pytest -q -s \
  python_tests/upstream/test_device_type.py \
  python_tests/upstream/test_map_to_binary.py::TestMapToBinaryCompatibility \
  python_tests/upstream/test_resampling_backend_selection.py \
  python_tests/test_native_numeric.py \
  python_tests/test_native_network.py \
  python_tests/test_adapters.py \
  --junitxml=validation/pytest-junit.xml "$@"
