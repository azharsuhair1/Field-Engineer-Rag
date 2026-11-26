"""Content-keyed file caches. Every key includes the model, so a model change never reuses stale results."""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from pathlib import Path

import numpy as np


def sha256_key(*parts: bytes | str | int | None) -> str:
    h = hashlib.sha256()
    for part in parts:
        if part is None:
            b = b"\x00none"
        elif isinstance(part, bytes):
            b = part
        else:
            b = str(part).encode("utf-8")
        h.update(len(b).to_bytes(8, "big"))
        h.update(b)
    return h.hexdigest()


def caption_cache_key(image_bytes: bytes, prompt_version: str, model: str) -> str:
    return sha256_key(image_bytes, prompt_version, model)


def embedding_cache_key(model: str, dims: int | None, prefix: str, text: str) -> str:
    return sha256_key(model, dims, prefix, text)


def _atomic_write(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, suffix=".tmp")
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(data)
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


class CaptionCache:
    def __init__(self, directory: Path) -> None:
        self.dir = directory

    def get(self, key: str) -> dict | None:
        path = self.dir / f"{key}.json"
        if not path.exists():
            return None
        return json.loads(path.read_text(encoding="utf-8"))

    def put(self, key: str, record: dict) -> None:
        _atomic_write(self.dir / f"{key}.json", json.dumps(record, indent=2).encode("utf-8"))


class EmbeddingCache:
    def __init__(self, directory: Path) -> None:
        self.dir = directory

    def get(self, key: str) -> np.ndarray | None:
        path = self.dir / f"{key}.npy"
        if not path.exists():
            return None
        return np.load(path)

    def put(self, key: str, vector: np.ndarray) -> None:
        self.dir.mkdir(parents=True, exist_ok=True)
        path = self.dir / f"{key}.npy"
        fd, tmp = tempfile.mkstemp(dir=self.dir, suffix=".npy")
        os.close(fd)
        try:
            np.save(tmp, np.asarray(vector, dtype=np.float32))
            os.replace(tmp, path)
        except BaseException:
            Path(tmp).unlink(missing_ok=True)
            raise
