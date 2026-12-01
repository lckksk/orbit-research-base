"""Deterministic, JSON-safe provenance primitives.

The functions in this module avoid hidden filesystem walks: callers explicitly
provide the source files that identify an experiment.  This keeps snapshots
auditable and makes a missing input a clear failure instead of a silent omission.
"""

from __future__ import annotations

from dataclasses import asdict, is_dataclass
from datetime import date, datetime
from enum import Enum
from hashlib import sha256
from importlib import import_module, metadata
import json
import math
import os
from pathlib import Path
import platform
import subprocess
from typing import Any, Iterable, Mapping, Sequence


# TudatPy's official Conda package exposes tudatpy.__version__ but, on Windows,
# does not install Python distribution metadata.  Keep this exception explicit:
# all other packages must provide standard metadata.
PACKAGE_VERSION_MODULE_FALLBACKS = {"tudatpy": "tudatpy"}


def file_sha256(path: str | Path) -> str:
    """Return a SHA-256 hex digest for *path*, failing clearly when it is absent."""
    candidate = Path(path)
    if not candidate.is_file():
        raise FileNotFoundError(f"Required file does not exist: {candidate}")

    digest = sha256()
    with candidate.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _relative_file(root: Path, relative_path: str | Path) -> tuple[str, Path]:
    root = root.resolve()
    candidate = (root / relative_path).resolve()
    try:
        normalized = candidate.relative_to(root).as_posix()
    except ValueError as error:
        raise ValueError(f"File escapes provenance root: {relative_path}") from error
    if not candidate.is_file():
        raise FileNotFoundError(f"Required file does not exist: {normalized}")
    return normalized, candidate


def build_file_manifest(root: str | Path, files: Iterable[str | Path]) -> list[dict[str, str]]:
    """Hash explicit files into a de-duplicated, lexicographically sorted manifest."""
    root_path = Path(root)
    resolved: dict[str, Path] = {}
    for item in files:
        normalized, candidate = _relative_file(root_path, item)
        resolved[normalized] = candidate
    return [
        {"path": normalized, "sha256": file_sha256(resolved[normalized])}
        for normalized in sorted(resolved)
    ]


def _canonical_json(value: Any) -> str:
    return json.dumps(
        json_safe(value),
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    )


def manifest_sha256(manifest: Sequence[Mapping[str, str]]) -> str:
    """Hash a manifest canonically, independent of caller dictionary ordering."""
    return sha256(_canonical_json(list(manifest)).encode("utf-8")).hexdigest()


def source_snapshot(root: str | Path, files: Iterable[str | Path]) -> dict[str, Any]:
    """Capture source contents and hashes in stable path order.

    Contents are retained intentionally: a Git HEAD alone cannot identify an
    uncommitted implementation.  Keep the caller-provided list small and free of
    credentials or private data.
    """
    root_path = Path(root)
    snapshot: list[dict[str, str]] = []
    for manifest_item in build_file_manifest(root_path, files):
        normalized, candidate = _relative_file(root_path, manifest_item["path"])
        try:
            content = candidate.read_text(encoding="utf-8")
        except UnicodeDecodeError as error:
            raise ValueError(f"Source snapshot requires UTF-8 text: {normalized}") from error
        snapshot.append(
            {
                "path": normalized,
                "sha256": manifest_item["sha256"],
                "content": content,
            }
        )
    return {
        "files": snapshot,
        "content_sha256": sha256(_canonical_json(snapshot).encode("utf-8")).hexdigest(),
    }


def package_versions(packages: Iterable[str], *, required: bool = False) -> dict[str, str | None]:
    """Return installed distribution versions; optionally fail for missing packages."""
    versions: dict[str, str | None] = {}
    missing: list[str] = []
    for package in sorted(set(packages), key=str.lower):
        try:
            versions[package] = metadata.version(package)
        except metadata.PackageNotFoundError:
            module_name = PACKAGE_VERSION_MODULE_FALLBACKS.get(package.lower())
            module_version = None
            if module_name:
                try:
                    module_version = getattr(import_module(module_name), "__version__", None)
                except ImportError:
                    module_version = None
            if module_version:
                versions[package] = str(module_version)
            else:
                versions[package] = None
                missing.append(package)
    if missing and required:
        raise RuntimeError(f"Required package metadata is unavailable: {', '.join(missing)}")
    return versions


def git_state(root: str | Path) -> dict[str, Any]:
    """Record Git HEAD and dirty state without treating an unavailable Git as HEAD."""
    root_path = Path(root).resolve()

    def run_git(*arguments: str) -> str:
        completed = subprocess.run(
            ["git", *arguments],
            cwd=root_path,
            check=False,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        if completed.returncode:
            detail = completed.stderr.strip() or completed.stdout.strip()
            raise RuntimeError(detail or f"git {' '.join(arguments)} failed")
        return completed.stdout.strip()

    try:
        return {"head": run_git("rev-parse", "HEAD"), "dirty": bool(run_git("status", "--porcelain"))}
    except (FileNotFoundError, RuntimeError) as error:
        return {"head": None, "dirty": None, "error": str(error)}


def json_safe(value: Any) -> Any:
    """Convert common provenance values to JSON-compatible data or fail explicitly."""
    if value is None or isinstance(value, (str, int, bool)):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError("Non-finite float values are not valid JSON provenance")
        return value
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, (datetime, date)):
        return value.isoformat()
    if isinstance(value, Enum):
        return json_safe(value.value)
    if is_dataclass(value) and not isinstance(value, type):
        return json_safe(asdict(value))
    if isinstance(value, Mapping):
        return {str(key): json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(item) for item in value]
    if isinstance(value, (set, frozenset)):
        converted = [json_safe(item) for item in value]
        return sorted(converted, key=_canonical_json)
    raise TypeError(f"Value of type {type(value).__name__} is not JSON serializable")


def _numeric_precision() -> dict[str, Any]:
    result: dict[str, Any] = {"python_float": "IEEE-754 binary64"}
    try:
        import numpy as np

        result.update(
            {
                "numpy_float64_epsilon": float(np.finfo(np.float64).eps),
                "numpy_float32_epsilon": float(np.finfo(np.float32).eps),
            }
        )
    except ImportError:
        result["numpy"] = "unavailable"
    return result


def build_provenance(
    root: str | Path,
    source_files: Iterable[str | Path],
    *,
    packages: Iterable[str] = (),
    require_packages: bool = False,
) -> dict[str, Any]:
    """Build a JSON-safe snapshot for an explicitly identified implementation."""
    root_path = Path(root).resolve()
    return {
        "schema_version": 1,
        "git": git_state(root_path),
        "source_snapshot": source_snapshot(root_path, source_files),
        "packages": package_versions(packages, required=require_packages),
        "runtime": {
            "python_version": platform.python_version(),
            "python_implementation": platform.python_implementation(),
            "platform": platform.platform(),
            "machine": platform.machine(),
            "processor": platform.processor() or None,
            "logical_cpu_count": os.cpu_count(),
            "numeric_precision": _numeric_precision(),
        },
    }


def write_json(path: str | Path, value: Any) -> None:
    """Write JSON deterministically with UTF-8 encoding."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(
        json.dumps(json_safe(value), ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
