#!/usr/bin/env python3
"""Recompute arithmetic for the selected fixed/joint reference comparison."""
from pathlib import Path
import subprocess
import sys
from publication_sources import resolve_reference_benchmark


def main():
    root, _ = resolve_reference_benchmark(require_complete=True)
    subprocess.run([sys.executable, str(root / 'run_all.py'), '--review'], check=True)


if __name__ == '__main__':
    main()
