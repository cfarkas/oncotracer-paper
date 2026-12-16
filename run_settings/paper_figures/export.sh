#!/usr/bin/env bash
set -Eeuo pipefail
here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
for python in "${PAPER_PDF_PYTHON:-}" "${FIG3_SLIDE_PYTHON:-LocalDisk66e19dbc80814b23/anaconda3/envs/lazyslide311/bin/python}" python3; do
    if [[ -n "$python" ]] && "$python" -c 'import pymupdf; assert hasattr(pymupdf.Page, "clip_to_rect")' 2>/dev/null; then
        exec "$python" -B "$here/export.py" "$@"
    fi
done
echo "Set PAPER_PDF_PYTHON to a Python with PyMuPDF supporting Page.clip_to_rect." >&2
exit 1

