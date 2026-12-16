#!/usr/bin/env bash
set -Eeuo pipefail
SCRIPT_DIR=$(cd -- "$(dirname -- "$(readlink -f -- "${BASH_SOURCE[0]}")")/.." && pwd)
PAPER_ROOT=${PAPER_ROOT:-$(cd -- "$SCRIPT_DIR/../.." && pwd)}
FIGURE_PYTHON=${FIGURE_PYTHON:-LocalDisk66e19dbc80814b23/anaconda3/bin/python}
BENCHMARK_CONTROL=${BENCHMARK_CONTROL:-LocalDiskfc7833762651e1fa/run_settings/benchmark_20261110}
BENCHMARK_ROOT=${BENCHMARK_ROOT:-LocalDiskc8b758b334f7610f/oncotracer_benchmark_07_11_2026}
export PAPER_ROOT FIGURE_PYTHON BENCHMARK_CONTROL BENCHMARK_ROOT
export PYTHONUNBUFFERED=1
export MPLBACKEND=Agg
