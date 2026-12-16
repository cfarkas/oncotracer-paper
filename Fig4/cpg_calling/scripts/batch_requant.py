"""Run the frozen matched native/ReQuant comparison for prepared libraries."""
import argparse
import csv
from collections import Counter
import json
import os
from pathlib import Path
import subprocess
import sys
from datetime import datetime, timezone

ROOT = Path(__file__).resolve().parents[1]
FIG4 = ROOT.parent


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--reference", type=Path, required=True)
    p.add_argument("--samples", nargs="+")
    p.add_argument("--threads", type=int, default=8)
    args = p.parse_args()
    with (FIG4 / "source_data/library_inventory.tsv").open() as f:
        inventory = list(csv.DictReader(f, delimiter="\t"))
    samples = args.samples or [row["sample"] for row in inventory]
    status_path = ROOT / "source_data/requant_batch_status.json"
    records = []
    for sample in samples:
        folder = ROOT / "pilot" / sample
        preparation = folder / "preparation.json"
        row = dict(sample=sample, checked_at=datetime.now(timezone.utc).isoformat())
        if not preparation.is_file():
            row.update(status="not_prepared", reason="preparation.json absent")
        else:
            info = json.loads(preparation.read_text())
            n = info.get("summary", {}).get("matched_signal_reads", 0)
            row["matched_signal_reads"] = n
            if n < 1:
                row.update(status="not_called", reason="No matched raw-signal reads; retain input audit")
            else:
                with (folder / "signals.tsv").open() as f:
                    acquisitions = Counter(r["acquisition_id"] for r in csv.DictReader(f, delimiter="\t"))
                signal_args = ["--pod5", str(folder / "matched.pod5")]
                if len(acquisitions) > 1:
                    converted = folder / "requant_multirun_signal"
                    convert = [str(ROOT / "tools/pod5_env/bin/python"), str(ROOT / "scripts/convert_multirun_pod5_for_requant.py"), "--pod5", str(folder / "matched.pod5"), "--out", str(converted), "--threads", str(args.threads)]
                    result = subprocess.run(convert, env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1", "OPENBLAS_NUM_THREADS": "1"})
                    if result.returncode:
                        raise RuntimeError("Acquisition-aware signal conversion failed for " + sample)
                    signal_args = ["--blow5", str(converted / "selected.blow5")]
                command = [sys.executable, str(ROOT / "scripts/run_requant.py"), *signal_args, "--reads", str(folder / "reads.fastq"), "--bam", str(folder / "standard.bam"), "--reference", str(args.reference.resolve()), "--out", str(folder / "requant"), "--threads", str(args.threads), "--resume"]
                print("Calling " + sample, flush=True)
                with (folder / "requant_batch.log").open("w") as log:
                    result = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, env={**os.environ, "OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "PYTHONDONTWRITEBYTECODE": "1"})
                row.update(status="complete" if result.returncode == 0 else "failed", returncode=result.returncode, command=command)
        records.append(row)
        temp = status_path.with_suffix(".tmp")
        temp.write_text(json.dumps(dict(phase="CpG_calling_only", records=records, original_signals_modified=False), indent=2) + "\n")
        temp.replace(status_path)
        print(sample + ": " + row["status"], flush=True)


if __name__ == "__main__":
    main()
