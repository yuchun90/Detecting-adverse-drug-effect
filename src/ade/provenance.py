"""Provenance helpers: file fingerprints, ID fingerprints, git commit, runtime environment."""

import hashlib
import platform
import subprocess
import sys
from importlib import metadata
from pathlib import Path


def sha256_file(path: Path) -> str:
    """Fingerprint a file. Reads 1 MB at a time, so even huge files never fill memory."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def ids_fingerprint(ids) -> str:
    """Fingerprint a set of IDs, independent of their order."""
    return hashlib.sha256("\n".join(sorted(ids)).encode()).hexdigest()


def git_commit() -> str | None:
    """Current commit of the code; append -dirty if there are uncommitted changes."""
    try:
        sha = subprocess.run(
            ["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True
        ).stdout.strip()
        changes = subprocess.run(
            ["git", "status", "--porcelain"], capture_output=True, text=True, check=True
        ).stdout.strip()
        return sha + ("-dirty" if changes else "")
    except (subprocess.CalledProcessError, FileNotFoundError):
        return None


def environment() -> dict:
    """The runtime environment: Python, OS, key package versions, code version."""
    packages = {}
    for name in ("pandas", "scikit-learn", "pyarrow", "pydantic"):
        try:
            packages[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            pass
    return {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "packages": packages,
        "git_commit": git_commit(),
    }
