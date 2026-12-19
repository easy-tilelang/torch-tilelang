"""Record software versions and the source actually used for a benchmark."""

from contextlib import suppress
import hashlib
from importlib.metadata import PackageNotFoundError, version
import os
from pathlib import Path
import platform
import subprocess

import torch_tilelang


def source_hash(source):
    digest = hashlib.sha256()
    for path in sorted((source / "torch_tilelang").rglob("*.py")):
        digest.update(path.relative_to(source).as_posix().encode() + b"\0" + path.read_bytes() + b"\0")
    return digest.hexdigest()


def software_versions():
    import tilelang

    # Source builds may override a distribution or have no installed metadata.
    versions = {}
    for name in ("torch", "torch-npu", "tilelang"):
        with suppress(PackageNotFoundError):
            versions[name] = version(name)
    versions["tilelang_runtime"] = tilelang.__version__
    cann = os.environ.get("ASCEND_TOOLKIT_HOME")
    manifests = {"driver": (Path("/usr/local/Ascend/driver/version.info"), "Version=")}
    if cann:
        manifests["cann_toolkit"] = (Path(cann) / (platform.machine() + "-linux") / "ascend_toolkit_install.info", "version=")
    for name, (path, prefix) in manifests.items():
        with suppress(OSError):
            versions[name] = next((line[len(prefix):] for line in path.read_text().splitlines() if line.startswith(prefix)), None)
    checkout = Path(tilelang.__file__).resolve().parents[1]
    for name, path in (("tilelang_git", checkout), ("tvm_git", checkout / "3rdparty/tvm")):
        if (path / ".git").exists():
            with suppress(OSError, subprocess.CalledProcessError):
                versions[name] = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=path, stderr=subprocess.DEVNULL, text=True).strip()
    return versions


def benchmark_metadata():
    source = Path(torch_tilelang.__file__).resolve().parents[1]
    return {"source_sha256": source_hash(source), "versions": software_versions()}
