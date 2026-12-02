"""Immutable store of raw API responses, one file per request, named by the request's hash.

Layout: `<root>/<source>/<sha256 of canonical request>.<ext>`, plus a `<same name>.meta` JSON
sidecar with the canonical request and fetch time. An existing file means the request was
already made, so fetchers read it instead of calling the API (resumable). Files are never
overwritten.

The root is the `RAW_DIR` environment variable (or `.env` entry), else `<project root>/data/raw`.
It is read here rather than in `evidence.config` so this module owns its one setting.
"""

import hashlib
import json
import os
import tempfile
from collections.abc import Mapping
from datetime import UTC, datetime
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

from evidence.config import PROJECT_ROOT

# Never part of a canonical request: credentials and caller identity do not change the response,
# and keeping them out means a keyed and a keyless run share one cache and no secret is hashed
# into a file name or written to a sidecar.
EXCLUDED_PARAMS = frozenset({"api_key", "email", "tool"})


class _RawStoreSettings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=PROJECT_ROOT / ".env", env_file_encoding="utf-8", extra="ignore"
    )

    raw_dir: Path = PROJECT_ROOT / "data" / "raw"


def default_root() -> Path:
    return _RawStoreSettings().raw_dir


def canonical_request(request: Mapping) -> str:
    """Stable JSON text for a request: sorted keys, no whitespace, credentials removed.

    Values must be JSON-serializable. Fragile: 500 and "500" hash differently, so callers must
    build a request from the same types every time.
    """
    clean = {k: v for k, v in request.items() if k not in EXCLUDED_PARAMS}
    return json.dumps(clean, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def request_key(request: Mapping) -> str:
    return hashlib.sha256(canonical_request(request).encode("utf-8")).hexdigest()


class RawStore:
    def __init__(self, root: Path | None = None):
        self.root = Path(root) if root is not None else default_root()

    def path(self, source: str, request: Mapping, ext: str) -> Path:
        if not source.isidentifier() or not ext.isalnum():
            raise ValueError(f"bad source or extension: {source!r}, {ext!r}")
        return self.root / source / f"{request_key(request)}.{ext}"

    def get(self, source: str, request: Mapping, ext: str) -> bytes | None:
        path = self.path(source, request, ext)
        return path.read_bytes() if path.exists() else None

    def put(self, source: str, request: Mapping, ext: str, body: bytes) -> Path:
        """Write a response once. Raises FileExistsError if this request is already stored."""
        path = self.path(source, request, ext)
        if path.exists():
            raise FileExistsError(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        meta = {
            "request": json.loads(canonical_request(request)),
            "fetched_at": datetime.now(UTC).isoformat(timespec="seconds"),
            "bytes": len(body),
        }
        meta_path = path.with_name(path.name + ".meta")
        # A sidecar without a body is left by a crash between the two writes; keep the first one.
        if not meta_path.exists():
            _write_once(meta_path, json.dumps(meta, indent=1).encode("utf-8"))
        # The body is written last, so its presence marks a complete entry.
        _write_once(path, body)
        return path

    def files(self, source: str, ext: str) -> list[Path]:
        return sorted((self.root / source).glob(f"*.{ext}"))


def _write_once(path: Path, data: bytes) -> None:
    """Atomic create-if-absent: write a temp file, then hard-link it to the final name.

    os.link fails if the target exists, so a concurrent or repeated write can never replace an
    existing file, and a crash mid-write leaves only a temp file behind.
    """
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=".tmp-")
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        os.link(tmp, path)
    finally:
        os.unlink(tmp)
