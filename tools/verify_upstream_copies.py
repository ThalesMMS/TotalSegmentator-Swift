#!/usr/bin/env python3
"""Verify byte identity against GitHub's original blob IDs, including whitespace."""
import hashlib
import json
from pathlib import Path

root=Path(__file__).resolve().parents[1]
manifest=json.loads((root/"validation/upstream-blobs.json").read_text())
for name,expected in manifest["files"].items():
    data=(root/"python_tests/upstream"/name).read_bytes()
    digest=hashlib.sha1(f"blob {len(data)}\0".encode()+data).hexdigest()
    if digest != expected:
        raise SystemExit(f"ALTERED UPSTREAM TEST: {name}: {digest} != {expected}")
    print(f"UNCHANGED {name} {digest}")
