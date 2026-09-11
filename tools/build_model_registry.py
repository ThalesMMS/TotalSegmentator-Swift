#!/usr/bin/env python3
"""Create an offline native model index. Does not download, convert or run weights."""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path


def build_registry(root: Path, bundles: list[Path]) -> dict:
    root = Path(root).resolve(strict=True)
    output = root / 'registry.json'
    if output.exists():
        raise FileExistsError(f'Refusing to overwrite {output}')
    if not bundles:
        raise ValueError('Explicitly select at least one exported bundle')
    entries, identities = [], set()
    for supplied in bundles:
        path = (root / supplied).resolve(strict=True)
        relative = path.relative_to(root)
        if relative == Path('.'):
            raise ValueError('A registered bundle must be a child of the registry root')
        manifest_path = path / 'task.json'
        manifest_path.resolve(strict=True).relative_to(path)
        raw = manifest_path.read_bytes()
        manifest = json.loads(raw)
        key = manifest['task'], manifest['profile']
        if manifest.get('format') != 'ts-swift-task-v1' or key[1] not in ('standard', 'fast', 'fastest'):
            raise ValueError('Unsupported task manifest')
        if not isinstance(key[0], str) or not key[0] or key in identities:
            raise ValueError(f'Duplicate or invalid task/profile: {key}')
        hashes = manifest.get('artifact_sha256')
        if not isinstance(hashes, dict) or not hashes:
            raise ValueError('Registered bundles require artifact checksums')
        for model in manifest['models']:
            for fold in model['folds']:
                for filename in ('graph.json', 'weights.safetensors'):
                    name = fold + '/' + filename
                    file = (path / name).resolve(strict=True)
                    file.relative_to(path)
                    if hashlib.sha256(file.read_bytes()).hexdigest() != hashes.get(name):
                        raise ValueError(f'Artifact checksum mismatch: {name}')
        identities.add(key)
        entries.append(dict(task=key[0], profile=key[1], path=relative.as_posix(),
                            manifest_sha256=hashlib.sha256(raw).hexdigest()))
    result = dict(format='ts-swift-registry-v1', entries=sorted(entries, key=lambda x: (x['task'], x['profile'])))
    # Exclusive creation; a concurrent writer cannot replace an existing registry.
    with output.open('x', encoding='utf-8') as handle:
        json.dump(result, handle, indent=2, allow_nan=False)
        handle.write('\n')
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('bundles', type=Path, nargs='+', help='Bundle paths relative to --root')
    args = parser.parse_args()
    build_registry(args.root, args.bundles)
    print(args.root / 'registry.json')
