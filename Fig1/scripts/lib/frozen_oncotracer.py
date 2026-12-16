"""Recreate the exact archived Figure 1 comparator from the maintained checkout."""
import atexit
from contextlib import ExitStack
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

_work = ExitStack()
atexit.register(_work.close)


@lru_cache(maxsize=2)
def frozen_runtime(provenance):
    evidence = json.loads(provenance.read_text())
    stage = Path(_work.enter_context(TemporaryDirectory(prefix="figure1-oncotracer-")))
    source = stage / "source"
    binary = stage / "oncotracer"
    subprocess.run(["git", "clone", "--quiet", "--shared", "--no-checkout", "--no-tags",
                    str(provenance.resolve().parents[2] / "oncotracer_v6_3"), str(source)], check=True)
    subprocess.run(["git", "-C", str(source), "checkout", "--quiet", "--detach",
                    evidence["source_commit"]], check=True)
    # The pinned builder verifies the checkout and its git archive before packaging.
    subprocess.run([sys.executable, "-B", str(source / "scripts/build_native_binary.py"),
                    "--root", str(source), "--output", str(binary),
                    "--source-commit", evidence["source_commit"], "--source-sha256",
                    evidence["source_sha256"]], check=True, stdout=subprocess.DEVNULL)
    with binary.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != evidence["binary_sha256"]:
            raise ValueError("Reconstructed Figure 1 executable differs from its archived checksum")
    return source, binary

