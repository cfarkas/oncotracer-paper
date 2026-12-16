#!/usr/bin/env bash
# Public files only. A lane can be resumed independently after a network outage.
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONDONTWRITEBYTECODE=1
mkdir -p Fig7/logs
if [[ ! -s Fig7/raw_data/registry/files.tsv ]]; then
  python Fig7/scripts/catalog.py
  python Fig7/scripts/acquire.py plan
fi
for spec in "${@:-geo:3 ena:7 bam:6 aux:2 signal:12}"; do
  for pair in $spec; do
    lane=${pair%:*}
    workers=${pair#*:}
    [[ "$lane" =~ ^(ena|geo|bam|aux|signal)$ && "$workers" =~ ^[0-9]+$ ]] || exit 2
    if tmux has-session -t "=fig7_$lane" 2>/dev/null; then continue; fi
    tmux new-session -d -s "fig7_$lane" -c "$PWD" "python -u Fig7/scripts/acquire.py fetch --lane '$lane' --workers '$workers' >> Fig7/logs/$lane.log 2>&1; echo \$? >Fig7/logs/$lane.exit"
  done
done
if [[ $# -eq 0 && ! -f Fig7/logs/pause_monitor ]] && ! tmux has-session -t '=fig7_monitor' 2>/dev/null; then
  tmux new-session -d -s fig7_monitor -c "$PWD" 'python -u Fig7/scripts/watch.py >> Fig7/logs/monitor.log 2>&1'
fi
