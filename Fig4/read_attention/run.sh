#!/usr/bin/env bash
set -Eeuo pipefail
root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
py="$root/../env/bin/python"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
case "${1:-}" in
  --prepare)
    mkdir -p "$root/inputs" "$root/logs"
    fetch() {
      local file="$root/inputs/$1" url="$2" digest="$3"
      if [[ -f "$file" ]] && [[ "$(sha256sum "$file" | cut -d' ' -f1)" == "$digest" ]]; then return; fi
      curl -fLsS --retry 3 --connect-timeout 15 --output "$file.part" "$url"
      local actual
      actual=$(sha256sum "$file.part" | cut -d' ' -f1)
      [[ "$actual" == "$digest" ]] || { echo "Source version differs at $url" >&2; return 1; }
      mv -- "$file.part" "$file"
    }
    fetch GSE186458_family.soft.gz https://ftp.ncbi.nlm.nih.gov/geo/series/GSE186nnn/GSE186458/soft/GSE186458_family.soft.gz 2a698d24bed062e09e99dc4189520f1cf402e1b4f61eb69c77e446ddfe0783bf
    fetch GSE339321_family.soft.gz https://ftp.ncbi.nlm.nih.gov/geo/series/GSE339nnn/GSE339321/soft/GSE339321_family.soft.gz 03cfa041f6f85e83a5e6407214c42905df9007dd407e72d889f5637a1c955652
    fetch Loyfer_supplementary_tables.xlsx 'https://media.springernature.com/full/springer-static/esm/art%3A10.1038%2Fs41586-022-05580-6/MediaObjects/41586_2022_5580_MOESM4_ESM.xlsx' b29ff29097f6bc990c81516c5b1fa0b461bff257dbe57c78dca6a622e88a5e7a
    "$py" "$root/prepare_patterns.py"
    "$py" "$root/prepare_native_sites.py"
    "$py" "$root/native_molecules.py" --check-clinical-input
    ;;
  --fit)
    for fold in 1 2 3; do
      for tissue in Blood CNS; do "$py" "$root/train.py" "$tissue" "$fold"; done
      "$py" "$root/train_native.py" "$fold"
    done
    "$py" "$root/../cns_fine/analyze.py"
    "$py" "$root/calibrate_blood.py"; "$py" "$root/score.py"
    ;;
  --score) "$py" "$root/../cns_fine/analyze.py"; "$py" "$root/calibrate_blood.py"; "$py" "$root/score.py" ;;
  *) echo 'Use --prepare to acquire indexed intervals, --fit to train and score all eligible comparisons, or --score to use saved predictions.' >&2; exit 2 ;;
esac
