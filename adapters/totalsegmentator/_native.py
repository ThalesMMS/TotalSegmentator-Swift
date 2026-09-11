"""Transport and representation conversion only; no segmentation algorithms."""
from __future__ import annotations
import base64
import json
import os
from pathlib import Path
import subprocess
import numpy as np

ROOT = Path(__file__).resolve().parents[2]

class UnsupportedOperation(NotImplementedError):
    pass


def executable() -> Path:
    override = os.environ.get("TS_SWIFT_BIN")
    if override:
        path = Path(override).expanduser().resolve()
        if not path.is_file():
            raise FileNotFoundError(f"TS_SWIFT_BIN not found: {path}")
        return path
    for config in ("release", "debug"):
        path = ROOT / ".build" / config / "ts-swift"
        if path.is_file():
            return path
    raise FileNotFoundError(f"Build the native backend first: swift build --package-path '{ROOT}' -c release")


def _json_representation(value):
    # nibabel returns NumPy scalars for pixdim; serialize representations, not algorithms.
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, os.PathLike):
        return os.fspath(value)
    raise TypeError(f"Unsupported RPC JSON representation: {type(value).__name__}")


def call(operation: str, **arguments):
    request = {"protocol": 1, "id": 1, "operation": operation, **arguments}
    result = subprocess.run(
        [str(executable())], input=json.dumps(request, allow_nan=False, default=_json_representation)+"\n",
        text=True, capture_output=True, timeout=float(os.environ.get("TS_SWIFT_TIMEOUT", "120")),
        check=False,
    )
    if result.returncode:
        raise RuntimeError(f"Native backend exited {result.returncode}: {result.stderr[-4000:]}")
    try:
        reply = json.loads(result.stdout)
    except json.JSONDecodeError as exc:
        raise RuntimeError(f"Malformed native reply: {result.stdout[:500]!r}") from exc
    if reply.get("protocol") != 1 or reply.get("backend") != "swift-native":
        raise RuntimeError("Wrong backend/protocol; refusing an unverified fallback")
    if not reply.get("ok"):
        error = reply.get("error", {})
        cls = UnsupportedOperation if error.get("code") == "unsupported_operation" else ValueError
        raise cls(error.get("message", "Native operation failed"))
    return reply["result"]


def pack(array) -> dict:
    data = np.asarray(array, dtype="<f8", order="C")
    return {"shape": list(data.shape), "dtype": "<f8", "base64": base64.b64encode(data.tobytes()).decode("ascii")}


def unpack(payload) -> np.ndarray:
    if payload.get("dtype") != "<f8":
        raise RuntimeError("Unexpected native tensor encoding")
    data = np.frombuffer(base64.b64decode(payload["base64"], validate=True), dtype="<f8")
    return data.reshape(payload["shape"]).copy()


def image_args(image) -> dict:
    return {"data": pack(image.get_fdata()), "affine": np.asarray(image.affine).tolist()}


def image_result(result, dtype=None):
    import nibabel as nib
    data = unpack(result["data"])
    if dtype is not None:
        data = data.astype(dtype)
    return nib.Nifti1Image(data, np.asarray(result["affine"]).reshape(4, 4))


def labels(mapping) -> dict:
    return {str(k): str(v) for k, v in mapping.items()}
