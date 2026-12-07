"""Write-once, hashed snapshots of preflight and model output.

The stage cache can rotate files, but these archives keep exactly what produced each edge.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

from .io_utils import sha256_json, read_json


def save_immutable_snapshot(paper_dir: Path, kind: str, value: dict) -> dict:
    if not kind.replace('_', '').isalnum():
        raise ValueError('snapshot kind must be alphanumeric/underscores')
    digest = sha256_json(value)
    path = Path(paper_dir) / 'snapshots' / f'{kind}_{digest}.json'
    path.parent.mkdir(parents=True, exist_ok=True)
    content = json.dumps(value, sort_keys=True, ensure_ascii=False, indent=2)
    try:
        with path.open('x', encoding='utf-8') as f:
            f.write(content)
    except FileExistsError:
        if sha256_json(read_json(path)) != digest:
            raise ValueError('Immutable snapshot file has been altered: '+str(path))
    return {'kind': kind, 'sha256': digest, 'path': str(path)}
