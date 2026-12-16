#!/usr/bin/env bash
set -Eeuo pipefail

trap 'echo "ERROR at line ${LINENO}: ${BASH_COMMAND}" >&2' ERR

###############################################################################
# Sturgeon CNS tumour classifier, sample-agnostic
#
# Output is controlled by:
#   --output /path/to/output_folder
#
# Input modes:
#   1) --modbams BAM1,BAM2
#   2) --modkit-extracts TXT1,TXT2
#   3) --modkit-pileups BED1,BED2
#   4) --samples SAMPLE1,SAMPLE2 with auto-search under --input-root
#
# Sturgeon requires Python >=3.7,<3.10, so this script installs it into
# a dedicated Conda Python 3.9 environment.
###############################################################################

LPWGS_ROOT="LocalDisk4f10f5e7384a1c44"

OUTPUT=""

SAMPLES_CSV=""
MODBAMS_CSV=""
MODKIT_EXTRACTS_CSV=""
MODKIT_PILEUPS_CSV=""

INPUT_ROOT="$LPWGS_ROOT"

REFERENCE_GENOME="hg38"
REFERENCE_FASTA="$LPWGS_ROOT/references/samurai_hg38/genome.fa"
REFERENCE_FASTA_EXPLICIT=false
THREADS=32

STURGEON_REPO_URL="https://github.com/UMCUGenetics/sturgeon"
STURGEON_ROOT="$LPWGS_ROOT/tools/sturgeon"
STURGEON_ENV="sturgeon_py39"

STURGEON_MODEL_DIR="$LPWGS_ROOT/resources/sturgeon_models"
MODEL_FILES_CSV=""
GENERAL_MODEL_URL="https://www.dropbox.com/s/yzca4exl40x9ukw/general.zip?dl=1"

MERGE_5HMC=true
FORCE=false

HARDWARE_MODE="auto"
GPU_DEVICES="all"

usage() {
  cat <<'EOF'
Usage:
  run_ont_sturgeon_samples.sh --output OUTDIR [input options]

Required:
  --output OUTDIR
      Output folder. Created if it does not exist.

Input mode A: auto-find modBAMs
  --samples SAMPLE1,SAMPLE2
      Searches under --input-root for matching modBAMs:
        <input-root>/**/modbam/<sample>.mod.sorted.bam

Input mode B: explicit modBAMs
  --modbams BAM1,BAM2
      Existing Dorado/Guppy modBAMs with MM/ML tags.
      If --samples is omitted, sample names are inferred from BAM filenames.

Input mode C: existing Modkit extract output
  --modkit-extracts TXT1,TXT2
      Files produced by:
        modkit extract full BAM OUT.txt --cpg --reference MATCHING_REFERENCE.fa
      or:
        modkit extract BAM OUT.txt --cpg --reference MATCHING_REFERENCE.fa

Input mode D: existing Modkit pileup output
  --modkit-pileups BED1,BED2
      Modkit pileup / bedMethyl files. .gz is accepted.

General:
  --samples LIST
      Comma-separated sample names matching the input list.

  --input-root DIR
      Search root for auto-finding modBAMs.
      Default: LocalDisk4f10f5e7384a1c44

  --reference-genome hg38|t2t
      Passed to sturgeon inputtobed.
      Default: hg38

  --reference-fasta FILE
      Matching reference FASTA for CpG-only extraction; defaults to locked hg38.

  --model-files FILE1,FILE2
      Comma-separated Sturgeon model ZIP files.
      If omitted, downloads/uses general.zip.

  --threads N
      Default: 32

  --no-merge-5hmc
      Do not convert 5hmC calls into 5mC before Sturgeon.
      Only applies when starting from modBAM.

  --force
      Re-run intermediate files even if present.

Hardware:
  --cpu
      Hide CUDA devices.

  --gpu
      Expose CUDA devices.

  --gpu-devices all|0|0,1
      CUDA devices to expose with --gpu.
      Default: all

  -h, --help
      Show this help.
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --output)
      OUTPUT="$2"; shift 2 ;;
    --samples)
      SAMPLES_CSV="$2"; shift 2 ;;
    --modbams)
      MODBAMS_CSV="$2"; shift 2 ;;
    --modkit-extracts)
      MODKIT_EXTRACTS_CSV="$2"; shift 2 ;;
    --modkit-pileups)
      MODKIT_PILEUPS_CSV="$2"; shift 2 ;;
    --input-root)
      INPUT_ROOT="$2"; shift 2 ;;
    --reference-genome)
      REFERENCE_GENOME="$2"; shift 2 ;;
    --reference-fasta)
      REFERENCE_FASTA="$2"; REFERENCE_FASTA_EXPLICIT=true; shift 2 ;;
    --model-files)
      MODEL_FILES_CSV="$2"; shift 2 ;;
    --threads)
      THREADS="$2"; shift 2 ;;
    --no-merge-5hmc)
      MERGE_5HMC=false; shift ;;
    --force)
      FORCE=true; shift ;;
    --cpu)
      HARDWARE_MODE="cpu"; shift ;;
    --gpu)
      HARDWARE_MODE="gpu"; shift ;;
    --gpu-devices)
      HARDWARE_MODE="gpu"; GPU_DEVICES="$2"; shift 2 ;;
    -h|--help)
      usage; exit 0 ;;
    *)
      echo "ERROR: unknown option: $1" >&2
      usage >&2
      exit 1 ;;
  esac
done

[[ "$REFERENCE_GENOME" == hg38 || "$REFERENCE_FASTA_EXPLICIT" == true ]] || { echo "Provide --reference-fasta matching the selected reference build" >&2; exit 2; }
[[ -s "$REFERENCE_FASTA" ]] || { echo "Missing reference FASTA for CpG-only extraction" >&2; exit 1; }
[[ -n "$OUTPUT" ]] || { echo "ERROR: --output is required" >&2; usage >&2; exit 1; }

###############################################################################
# Environment
###############################################################################

source LocalDisk66e19dbc80814b23/anaconda3/etc/profile.d/conda.sh
conda activate base

command -v git >/dev/null 2>&1 || { echo "Missing git; run step 00." >&2; exit 1; }
command -v curl >/dev/null 2>&1 || { echo "Missing curl; run step 00." >&2; exit 1; }
command -v samtools >/dev/null 2>&1 || { echo "ERROR: samtools not found" >&2; exit 1; }
command -v modkit >/dev/null 2>&1 || { echo "ERROR: modkit not found" >&2; exit 1; }

###############################################################################
# Hardware mode
###############################################################################

if [[ "$HARDWARE_MODE" == "cpu" ]]; then
  export CUDA_VISIBLE_DEVICES=""
  echo "Hardware mode: CPU. CUDA_VISIBLE_DEVICES is empty."
elif [[ "$HARDWARE_MODE" == "gpu" ]]; then
  if [[ "$GPU_DEVICES" == "all" ]]; then
    unset CUDA_VISIBLE_DEVICES || true
    echo "Hardware mode: GPU. All visible CUDA devices are allowed."
  else
    export CUDA_VISIBLE_DEVICES="$GPU_DEVICES"
    echo "Hardware mode: GPU. CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES"
  fi
else
  echo "Hardware mode: auto. CUDA visibility unchanged."
fi

###############################################################################
# Helpers
###############################################################################

sanitize_id() {
  local s="$1"
  s="${s// /_}"
  printf '%s' "$s" | sed 's/[^A-Za-z0-9_.-]/_/g'
}

csv_to_array() {
  local csv="$1"
  local -n arr_ref="$2"

  csv="${csv//;/,}"
  csv="${csv// /}"

  if [[ -z "$csv" ]]; then
    arr_ref=()
  else
    IFS=',' read -r -a arr_ref <<< "$csv"
  fi
}

sample_from_path() {
  local p="$1"
  local b
  b="$(basename "$p")"

  b="${b%.gz}"
  b="${b%.bed}"
  b="${b%.txt}"
  b="${b%.bam}"

  b="${b%.sorted}"
  b="${b%.mod}"
  b="${b%.modkit_extract}"
  b="${b%.CpG}"
  b="${b%.combined_5mC_5hmC}"
  b="${b%.separate_5mC_5hmC}"

  printf '%s' "$b"
}

find_modbam_for_sample() {
  local sample="$1"
  local root="$2"

  find "$root" \
    -type f \
    \( -path "*/modbam/${sample}.mod.sorted.bam" -o -name "${sample}.mod.sorted.bam" -o -name "${sample}*.mod.sorted.bam" \) \
    -printf '%T@ %p\n' 2>/dev/null \
    | sort -nr \
    | awk 'NR==1{$1=""; sub(/^ /,""); print}'
}

run_modkit_adjust() {
  local in_bam="$1"
  local out_bam="$2"
  local log_prefix="$3"

  rm -f "$out_bam" "$out_bam.bai" "$out_bam.csi"

  if modkit adjust-mods "$in_bam" "$out_bam" --convert h m \
      > "${log_prefix}.stdout.log" 2> "${log_prefix}.stderr.log"; then
    return 0
  fi

  rm -f "$out_bam" "$out_bam.bai" "$out_bam.csi"

  if modkit adjust-mods --convert h m "$in_bam" "$out_bam" \
      > "${log_prefix}.alt.stdout.log" 2> "${log_prefix}.alt.stderr.log"; then
    return 0
  fi

  return 1
}

run_modkit_extract() {
  local bam="$1"
  local out_txt="$2"
  local log_prefix="$3"

  rm -f "$out_txt"

  if modkit extract full "$bam" "$out_txt" --cpg --reference "$REFERENCE_FASTA" --threads "$THREADS" \
      > "${log_prefix}.stdout.log" 2> "${log_prefix}.stderr.log"; then
    return 0
  fi

  rm -f "$out_txt"

  if modkit extract "$bam" "$out_txt" --cpg --reference "$REFERENCE_FASTA" --threads "$THREADS" \
      > "${log_prefix}.legacy.stdout.log" 2> "${log_prefix}.legacy.stderr.log"; then
    return 0
  fi

  return 1
}

copy_or_link() {
  local src="$1"
  local dest="$2"

  rm -f "$dest"

  if ln "$src" "$dest" 2>/dev/null; then
    return 0
  fi

  if ln -s "$src" "$dest" 2>/dev/null; then
    return 0
  fi

  cp -f "$src" "$dest"
}

###############################################################################
# Resolve output
###############################################################################

OUTPUT="$(readlink -m "$OUTPUT")"

mkdir -p "$OUTPUT"/{input,adjusted_bam,modkit_extract,modkit_pileup,sturgeon_bed,predictions,logs}

###############################################################################
# Resolve input mode
###############################################################################

declare -a SAMPLES
declare -a MODBAMS
declare -a MODKIT_EXTRACTS
declare -a MODKIT_PILEUPS
declare -a MODEL_FILES

csv_to_array "$SAMPLES_CSV" SAMPLES
csv_to_array "$MODBAMS_CSV" MODBAMS
csv_to_array "$MODKIT_EXTRACTS_CSV" MODKIT_EXTRACTS
csv_to_array "$MODKIT_PILEUPS_CSV" MODKIT_PILEUPS

input_modes=0
[[ ${#MODBAMS[@]} -gt 0 ]] && input_modes=$(( input_modes + 1 ))
[[ ${#MODKIT_EXTRACTS[@]} -gt 0 ]] && input_modes=$(( input_modes + 1 ))
[[ ${#MODKIT_PILEUPS[@]} -gt 0 ]] && input_modes=$(( input_modes + 1 ))

if (( input_modes > 1 )); then
  echo "ERROR: choose only one input mode: --modbams OR --modkit-extracts OR --modkit-pileups." >&2
  exit 1
fi

INPUT_MODE=""

if (( ${#MODBAMS[@]} > 0 )); then
  INPUT_MODE="modbam"
elif (( ${#MODKIT_EXTRACTS[@]} > 0 )); then
  INPUT_MODE="modkit_extract"
elif (( ${#MODKIT_PILEUPS[@]} > 0 )); then
  INPUT_MODE="modkit_pileup"
else
  INPUT_MODE="auto_modbam"
fi

if [[ "$INPUT_MODE" == "auto_modbam" ]]; then
  if (( ${#SAMPLES[@]} == 0 )); then
    echo "ERROR: provide --samples or explicit input files." >&2
    usage >&2
    exit 1
  fi

  INPUT_ROOT="$(readlink -f "$INPUT_ROOT")"

  for i in "${!SAMPLES[@]}"; do
    SAMPLES[$i]="$(sanitize_id "${SAMPLES[$i]}")"
    bam="$(find_modbam_for_sample "${SAMPLES[$i]}" "$INPUT_ROOT")"

    if [[ -z "$bam" || ! -s "$bam" ]]; then
      echo "ERROR: could not find modBAM for sample: ${SAMPLES[$i]}" >&2
      echo "Search root: $INPUT_ROOT" >&2
      exit 1
    fi

    MODBAMS+=("$bam")
  done

  INPUT_MODE="modbam"
fi

if [[ "$INPUT_MODE" == "modbam" ]]; then
  for i in "${!MODBAMS[@]}"; do
    MODBAMS[$i]="$(readlink -f "${MODBAMS[$i]}")"
    [[ -s "${MODBAMS[$i]}" ]] || { echo "ERROR: missing modBAM: ${MODBAMS[$i]}" >&2; exit 1; }
  done

  if (( ${#SAMPLES[@]} == 0 )); then
    for p in "${MODBAMS[@]}"; do
      SAMPLES+=("$(sanitize_id "$(sample_from_path "$p")")")
    done
  fi

  input_count="${#MODBAMS[@]}"

elif [[ "$INPUT_MODE" == "modkit_extract" ]]; then
  for i in "${!MODKIT_EXTRACTS[@]}"; do
    MODKIT_EXTRACTS[$i]="$(readlink -f "${MODKIT_EXTRACTS[$i]}")"
    [[ -s "${MODKIT_EXTRACTS[$i]}" ]] || { echo "ERROR: missing modkit extract file: ${MODKIT_EXTRACTS[$i]}" >&2; exit 1; }
  done

  if (( ${#SAMPLES[@]} == 0 )); then
    for p in "${MODKIT_EXTRACTS[@]}"; do
      SAMPLES+=("$(sanitize_id "$(sample_from_path "$p")")")
    done
  fi

  input_count="${#MODKIT_EXTRACTS[@]}"

elif [[ "$INPUT_MODE" == "modkit_pileup" ]]; then
  for i in "${!MODKIT_PILEUPS[@]}"; do
    MODKIT_PILEUPS[$i]="$(readlink -f "${MODKIT_PILEUPS[$i]}")"
    [[ -s "${MODKIT_PILEUPS[$i]}" ]] || { echo "ERROR: missing modkit pileup file: ${MODKIT_PILEUPS[$i]}" >&2; exit 1; }
  done

  if (( ${#SAMPLES[@]} == 0 )); then
    for p in "${MODKIT_PILEUPS[@]}"; do
      SAMPLES+=("$(sanitize_id "$(sample_from_path "$p")")")
    done
  fi

  input_count="${#MODKIT_PILEUPS[@]}"
else
  echo "ERROR: invalid input mode: $INPUT_MODE" >&2
  exit 1
fi

if (( ${#SAMPLES[@]} != input_count )); then
  echo "ERROR: --samples count does not match input count." >&2
  echo "Samples: ${#SAMPLES[@]}" >&2
  echo "Inputs : $input_count" >&2
  exit 1
fi

for i in "${!SAMPLES[@]}"; do
  SAMPLES[$i]="$(sanitize_id "${SAMPLES[$i]}")"
done

###############################################################################
# Resolve model files
###############################################################################

if [[ -n "$MODEL_FILES_CSV" ]]; then
  csv_to_array "$MODEL_FILES_CSV" MODEL_FILES

  for i in "${!MODEL_FILES[@]}"; do
    MODEL_FILES[$i]="$(readlink -f "${MODEL_FILES[$i]}")"
    [[ -s "${MODEL_FILES[$i]}" ]] || { echo "ERROR: model file missing: ${MODEL_FILES[$i]}" >&2; exit 1; }
  done
else
  mkdir -p "$STURGEON_MODEL_DIR"
  GENERAL_MODEL="$STURGEON_MODEL_DIR/general.zip"

  [[ -s "$GENERAL_MODEL" ]] || { echo "Missing locked Sturgeon model; run step 00." >&2; exit 1; }

  MODEL_FILES=("$GENERAL_MODEL")
fi

###############################################################################
# Install Sturgeon in Python 3.9 Conda env
###############################################################################

# Reproduction runner: installation is exclusively step 00.
[[ -d "LocalDisk66e19dbc80814b23/anaconda3/envs/$STURGEON_ENV/conda-meta" ]] || { echo "Missing locked Sturgeon environment; run step 00." >&2; exit 1; }
[[ -d "$STURGEON_ROOT/.git" ]] || { echo "Missing pinned Sturgeon source; run step 00." >&2; exit 1; }
conda run -n "$STURGEON_ENV" sturgeon --help >/dev/null

STURGEON_STREAM_HELPER="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)/sturgeon_stream.py"
STURGEON_CMD=(conda run -n "$STURGEON_ENV" python "$STURGEON_STREAM_HELPER")

###############################################################################
# Report
###############################################################################

echo
echo "============================================================================"
echo "Sturgeon run"
echo "============================================================================"
echo "Input mode       : $INPUT_MODE"
echo "Samples          : ${SAMPLES[*]}"
echo "Reference genome : $REFERENCE_GENOME"
echo "Model files      : ${MODEL_FILES[*]}"
echo "Output           : $OUTPUT"
echo "Merge 5hmC->5mC  : $MERGE_5HMC"
echo "Hardware mode    : $HARDWARE_MODE"
echo "GPU devices      : $GPU_DEVICES"
echo "Sturgeon env     : $STURGEON_ENV"
echo "============================================================================"
echo

###############################################################################
# Run Sturgeon per sample
###############################################################################

REQUESTED_FORCE="$FORCE"
for idx in "${!SAMPLES[@]}"; do
  FORCE="$REQUESTED_FORCE"
  sample="${SAMPLES[$idx]}"

  sample_out="$OUTPUT/predictions/$sample"
  extract_dir="$OUTPUT/modkit_extract/$sample"
  pileup_dir="$OUTPUT/modkit_pileup/$sample"
  bed_dir="$OUTPUT/sturgeon_bed/$sample"

  mkdir -p "$sample_out" "$extract_dir" "$pileup_dir" "$bed_dir"

  echo
  echo "----------------------------------------------------------------------------"
  echo "Sample: $sample"
  echo "----------------------------------------------------------------------------"

  # An old unrestricted BED/extract cannot be reused merely because it exists.
  case "$INPUT_MODE" in
    modbam) fingerprint_input="${MODBAMS[$idx]}" ;;
    modkit_extract) fingerprint_input="${MODKIT_EXTRACTS[$idx]}" ;;
    modkit_pileup) fingerprint_input="${MODKIT_PILEUPS[$idx]}" ;;
  esac
  preprocessing_receipt="$OUTPUT/logs/${sample}.cpg_preprocessing.sha256"
  preprocessing_key=$(python - "$fingerprint_input" "$REFERENCE_FASTA" "$REFERENCE_GENOME" "$MERGE_5HMC" "$(dirname -- "${BASH_SOURCE[0]}")/../sturgeon_stream.py" <<'CPG_KEY'
import hashlib,json,sys
from pathlib import Path
def identity(path):
 p=Path(path).resolve();s=p.stat();return {'path':str(p),'size':s.st_size,'mtime_ns':s.st_mtime_ns}
payload={'policy':'reference_CpG_context_v1','input':identity(sys.argv[1]),'reference':identity(sys.argv[2]),'build':sys.argv[3],'merge_5hmC':sys.argv[4],'helper_sha256':hashlib.sha256(Path(sys.argv[5]).read_bytes()).hexdigest()}
print(hashlib.sha256(json.dumps(payload,sort_keys=True).encode()).hexdigest())
CPG_KEY
  )
  if [[ ! -s "$preprocessing_receipt" || "$(cat "$preprocessing_receipt")" != "$preprocessing_key" ]]; then
    FORCE=true
  fi
  predict_input=""

  if [[ "$INPUT_MODE" == "modbam" ]]; then
    modbam="${MODBAMS[$idx]}"

    echo "Input modBAM: $modbam"

    [[ -s "$modbam.bai" || -s "$modbam.csi" ]] || samtools index -@ "$THREADS" "$modbam"

    use_bam="$modbam"

    if [[ "$MERGE_5HMC" == "true" ]]; then
      adjusted="$OUTPUT/adjusted_bam/${sample}.5hmC_as_5mC.mod.sorted.bam"

      if [[ "$FORCE" == "true" || ! -s "$adjusted" ]]; then
        echo "Trying to convert 5hmC calls to 5mC for Sturgeon..."

        if run_modkit_adjust "$modbam" "$adjusted" "$OUTPUT/logs/${sample}.modkit_adjust_mods"; then
          samtools index -@ "$THREADS" "$adjusted"
          use_bam="$adjusted"
        else
          echo "ERROR: 5hmC-to-5mC preprocessing failed; a different scientific input will not be substituted." >&2
          exit 1
        fi
      else
        use_bam="$adjusted"
      fi
    fi

    extract_txt="$extract_dir/${sample}.modkit_extract.txt"

    if [[ "$FORCE" == "true" || ! -s "$extract_txt" ]]; then
      echo "Running modkit extract..."
      run_modkit_extract "$use_bam" "$extract_txt" "$OUTPUT/logs/${sample}.modkit_extract" || {
        echo "ERROR: modkit extract failed for sample: $sample" >&2
        exit 1
      }
    fi

    [[ -s "$extract_txt" ]] || { echo "ERROR: empty extract file: $extract_txt" >&2; exit 1; }

    if [[ "$FORCE" == "true" || ! "$(find "$bed_dir" -type f 2>/dev/null | head -1)" ]]; then
      echo "Converting modkit extract output to Sturgeon BED..."
      "${STURGEON_CMD[@]}" inputtobed \
        -i "$extract_dir" \
        -o "$bed_dir" \
        -s modkit \
        --reference-genome "$REFERENCE_GENOME" \
        > "$OUTPUT/logs/${sample}.sturgeon_inputtobed.stdout.log" \
        2> "$OUTPUT/logs/${sample}.sturgeon_inputtobed.stderr.log"
    fi

    predict_input="$bed_dir"

  elif [[ "$INPUT_MODE" == "modkit_extract" ]]; then
    src="${MODKIT_EXTRACTS[$idx]}"
    dest="$extract_dir/${sample}.modkit_extract.txt"

    echo "Input modkit extract: $src"

    if [[ "$FORCE" == "true" || ! -s "$dest" ]]; then
      copy_or_link "$src" "$dest"
    fi

    if [[ "$FORCE" == "true" || ! "$(find "$bed_dir" -type f 2>/dev/null | head -1)" ]]; then
      echo "Converting existing modkit extract output to Sturgeon BED..."
      "${STURGEON_CMD[@]}" inputtobed \
        -i "$extract_dir" \
        -o "$bed_dir" \
        -s modkit \
        --reference-genome "$REFERENCE_GENOME" \
        > "$OUTPUT/logs/${sample}.sturgeon_inputtobed.stdout.log" \
        2> "$OUTPUT/logs/${sample}.sturgeon_inputtobed.stderr.log"
    fi

    predict_input="$bed_dir"

  elif [[ "$INPUT_MODE" == "modkit_pileup" ]]; then
    src="${MODKIT_PILEUPS[$idx]}"
    pileup_uncompressed="$pileup_dir/${sample}.modkit_pileup.bed"
    bed_file="$bed_dir/${sample}.sturgeon.bed"

    echo "Input modkit pileup: $src"

    if [[ "$FORCE" == "true" || ! -s "$pileup_uncompressed" ]]; then
      if [[ "$src" == *.gz ]]; then
        gzip -dc "$src" > "$pileup_uncompressed"
      else
        copy_or_link "$src" "$pileup_uncompressed"
      fi
    fi

    if [[ "$FORCE" == "true" || ! -s "$bed_file" ]]; then
      echo "Converting existing modkit pileup output to Sturgeon BED..."
      "${STURGEON_CMD[@]}" inputtobed \
        -i "$pileup_uncompressed" \
        -o "$bed_file" \
        -s modkit_pileup \
        --reference-genome "$REFERENCE_GENOME" \
        > "$OUTPUT/logs/${sample}.sturgeon_inputtobed_pileup.stdout.log" \
        2> "$OUTPUT/logs/${sample}.sturgeon_inputtobed_pileup.stderr.log"
    fi

    predict_input="$bed_file"
  fi

  printf '%s\n' "$preprocessing_key" > "$preprocessing_receipt"
  mkdir -p "$OUTPUT/qc"
  qc_marker="$OUTPUT/qc/${sample}.no_observed_cpgs.json"
  # A zero-probe vector has no biological classification, even if the model returns scores.
  probe_count=$(python - "$bed_dir" <<'CPG_COUNT'
import sys
from pathlib import Path
files=list(Path(sys.argv[1]).glob('*.bed'))
if not files:raise SystemExit('Missing Sturgeon BED output')
print(sum(max(0,sum(1 for _ in f.open())-1) for f in files))
CPG_COUNT
  )
  if [[ "$probe_count" -eq 0 ]]; then
    python - "$qc_marker" "$sample" <<'CPG_QC'
import json,sys
from pathlib import Path
Path(sys.argv[1]).write_text(json.dumps({'sample':sys.argv[2],'covered_probes':0,'reason':'No observed Sturgeon CpGs after reference-CpG preprocessing'},indent=2)+'\n')
CPG_QC
    echo "${sample}: no observed CpGs; classifier skipped."
    continue
  fi

  python - "$qc_marker" <<'CPG_CLEAR'
import sys
from pathlib import Path
Path(sys.argv[1]).unlink(missing_ok=True)
CPG_CLEAR
  echo "Running Sturgeon predict..."
  "${STURGEON_CMD[@]}" predict \
    -i "$predict_input" \
    -o "$sample_out" \
    --model-files "${MODEL_FILES[@]}" \
    --plot-results \
    > "$OUTPUT/logs/${sample}.sturgeon_predict.stdout.log" \
    2> "$OUTPUT/logs/${sample}.sturgeon_predict.stderr.log"

  echo "Prediction files for $sample:"
  find "$sample_out" -type f | sort

  for csv in "$sample_out"/*.csv; do
    [[ -s "$csv" ]] || continue
    echo
    echo "Top rows: $csv"
    head -20 "$csv"
  done
done

echo
echo "Done."
echo "Output:"
echo "  $OUTPUT"
