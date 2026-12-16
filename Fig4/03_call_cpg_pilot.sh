#!/usr/bin/env bash
set -Eeuo pipefail
FIG4_ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
mapfile -t FIG4_SAMPLES < <("$FIG4_ROOT/env/bin/python" -c 'import csv,sys; print("\n".join(r["sample"] for r in csv.DictReader(open(sys.argv[1]),delimiter="\t")))' "$FIG4_ROOT/cpg_calling/source_data/pilot_manifest.tsv")
"$FIG4_ROOT/env/bin/python" "$FIG4_ROOT/cpg_calling/scripts/batch_requant.py" --reference "$FIG4_ROOT/../oncotracer_outputs/Illumina_Fresh/reference/references/samurai_hg38/genome.fa" --threads 8
"$FIG4_ROOT/env/bin/python" "$FIG4_ROOT/cpg_calling/scripts/launch_cpg_calling.py" pilot --samples "${FIG4_SAMPLES[@]}"
"$FIG4_ROOT/cpg_calling/tools/rockfish/env/bin/python" "$FIG4_ROOT/cpg_calling/scripts/run_rockfish_pilot.py" --samples "${FIG4_SAMPLES[@]}" --resume --batch-size 128 --workers 2
