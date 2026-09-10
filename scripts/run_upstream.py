#!/usr/bin/env python3
"""Run unchanged tests IN an existing upstream checkout against the adapter package.

No files are patched or skipped. Unimplemented imports/operations fail normally.
This is NOT an end-to-end certification command: upstream E2E assertions can inspect
old prediction outputs. Fresh output provenance is emitted by the bounded exported-model Swift pipeline.
Complete task/model/corpus compatibility is NOT established by this runner.
"""
from __future__ import annotations
import argparse
import os
from pathlib import Path
import subprocess
import shutil
import sys

ROOT=Path(__file__).resolve().parents[1]
PIN="b9e0de67059799e93e63a9f09bbfd99a300312d9"

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("repository",type=Path)
    parser.add_argument("--allow-other-commit",action="store_true")
    args,pytest_args=parser.parse_known_args()
    repo=args.repository.expanduser().resolve()
    if not (repo/"tests").is_dir() or not (repo/"totalsegmentator").is_dir():
        parser.error("Expected the complete upstream source checkout")
    head=subprocess.run(["git","-C",str(repo),"rev-parse","HEAD"],check=True,text=True,capture_output=True).stdout.strip()
    if head != PIN and not args.allow_other_commit:
        parser.error(f"Expected {PIN}, found {head}; explicitly pass --allow-other-commit to compare another snapshot")
    sys.path.insert(0,str(ROOT/"adapters"))
    import totalsegmentator
    from totalsegmentator._native import call
    if not getattr(totalsegmentator,"NATIVE_BACKEND",False):
        raise SystemExit("The original Python package was imported. Refusing to run.")
    assert call("capabilities")["backend"]=="swift-native"
    # Prevent subprocess calls from silently selecting the original TotalSegmentator CLI.
    shim = ROOT/"adapters/cli/TotalSegmentator"
    if not os.access(shim,os.X_OK):
        parser.error(f"CLI shim is not executable. Run: chmod +x '{shim}'")
    os.environ["PATH"]=str(ROOT/"adapters/cli")+os.pathsep+os.environ.get("PATH","")
    if Path(shutil.which("TotalSegmentator") or "").resolve() != shim.resolve():
        parser.error("The native CLI shim is not first on PATH; refusing upstream execution")
    os.environ["PYTHONPATH"]=str(ROOT/"adapters")+os.pathsep+os.environ.get("PYTHONPATH","")
    os.chdir(repo)
    sys.path.insert(1,str(repo))
    import pytest
    print("Native adapter enabled. This incomplete port is expected to FAIL the full upstream suite.")
    print("Passing output-file assertions alone does not prove fresh Swift inference.")
    code=int(pytest.main(pytest_args or [str(repo/"tests"),"-q"]))
    leaked=[]
    for name,module in list(sys.modules.items()):
        path=getattr(module,"__file__",None)
        if name.startswith("totalsegmentator") and path:
            try: Path(path).resolve().relative_to(repo/"totalsegmentator")
            except ValueError: continue
            leaked.append(name)
    if leaked:
        print("Original backend modules were loaded; refusing native-parity certification:",leaked)
        return 2
    return code

if __name__=="__main__":
    raise SystemExit(main())
