#!/usr/bin/env python3
"""Validate the completed reference comparison matching the selected figure calls."""
import subprocess
import sys
from publication_sources import resolve_reference_benchmark


def main():
    root,source=resolve_reference_benchmark(require_complete=True)
    api=source['api']
    subprocess.run([sys.executable,str(root/api['validator']['script']),*api['validator']['arguments']],check=True)
    print('Validated matched reference results:',source['caller_scope'])


if __name__=='__main__':main()
