"""Atomic JSON disk cache with complete caller-supplied identity."""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from pathlib import Path
from typing import Any


class CacheCorruptionError(ValueError):
    """An existing cache entry cannot safely be reused."""


def _encoded(value: Any) -> bytes:
    return json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")


class DiskCache:
    """Cache JSON values, keyed by identity, operation and full input payload.

    Dict key ordering is canonicalized; list ordering is retained, including
    document order. Identity should include model/tokenizer revisions, dtype,
    runtime versions and all generation/scoring configuration.
    """

    def __init__(self, root: str | Path, identity: dict) -> None:
        self.root = Path(root)
        # Snapshot mutable identity so later caller mutations cannot change keys.
        self.identity = json.loads(_encoded(identity))

    def _entry(self, kind: str, payload: dict) -> tuple[str, Path]:
        key = hashlib.sha256(
            _encoded({"identity": self.identity, "kind": kind, "payload": payload})
        ).hexdigest()
        return key, self.root / key[:2] / f"{key}.json"

    def get(self, kind: str, payload: dict) -> Any:
        key, path = self._entry(kind, payload)
        try:
            raw = path.read_bytes()
        except FileNotFoundError:
            return None
        try:
            entry = json.loads(raw)
            if (
                not isinstance(entry, dict)
                or entry.get("key") != key
                or "value" not in entry
            ):
                raise ValueError("Invalid cache envelope")
            # Detect syntactically valid corruption as well as truncated writes.
            if (
                entry.get("checksum")
                != hashlib.sha256(_encoded(entry["value"])).hexdigest()
            ):
                raise ValueError("Cache value checksum mismatch")
            return entry["value"]
        except (ValueError, TypeError, UnicodeError) as exc:
            raise CacheCorruptionError(f"Corrupt cache entry {path}: {exc}") from exc

    def put(self, kind: str, payload: dict, value: Any) -> None:
        key, path = self._entry(kind, payload)
        contents = _encoded(
            {
                "key": key,
                "value": value,
                "checksum": hashlib.sha256(_encoded(value)).hexdigest(),
            }
        )
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = None
        try:
            with tempfile.NamedTemporaryFile(
                dir=path.parent, suffix=".tmp", delete=False
            ) as handle:
                temporary = Path(handle.name)
                handle.write(contents)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(temporary, path)
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)
