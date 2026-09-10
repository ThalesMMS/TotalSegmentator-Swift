"""Compatibility imports for tests; all numerical operations run in native Swift.

Put this directory before the original repository on PYTHONPATH, or use
scripts/run_upstream.py. There is deliberately no fallback to the Python backend.
"""
__version__ = "0.1.0-swift-experimental"
NATIVE_BACKEND = True
