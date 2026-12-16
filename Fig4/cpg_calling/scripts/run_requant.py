"""Run matched native-f5c and ReQuant models on an explicitly selected pilot.

Inputs are immutable. This copies the read sequences and raw signals before
indexing, reuses the existing BAM/reference indexes, and writes only under out.
No biological ground-truth accuracy is inferred from agreement with Dorado.
"""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import time

ROOT = Path(__file__).resolve().parents[1]
MODEL = ROOT / "raw_data/requant/models"
THREAD_ENV = {"OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "PYTHONDONTWRITEBYTECODE": "1"}


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def describe(path, digest=True):
    path = path.resolve()
    value = dict(path=str(path), bytes=path.stat().st_size, mtime_ns=path.stat().st_mtime_ns)
    if digest:
        value["sha256"] = sha(path)
    return value


def atomic_json(path, data):
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(data, indent=2) + "\n")
    temp.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    raw = parser.add_mutually_exclusive_group(required=True)
    raw.add_argument("--pod5", type=Path, help="One selected-read POD5 file.")
    raw.add_argument("--blow5", type=Path, help="One selected-read BLOW5 file.")
    parser.add_argument("--reads", required=True, type=Path, help="FASTA/FASTQ matching the selected reads; no compression.")
    parser.add_argument("--bam", required=True, type=Path, help="Coordinate-sorted, indexed, selected-read BAM.")
    parser.add_argument("--reference", required=True, type=Path, help="Same FASTA used for the BAM; existing .fai required.")
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--min-mapq", type=int, default=20)
    parser.add_argument("--min-recalib-events", type=int, default=200)
    parser.add_argument("--llr-threshold", type=float, default=2.5)
    parser.add_argument("--cuda-device", type=int, help="Use CUDA only when explicitly requested; default CPU.")
    parser.add_argument("--cuda-mem-frac", type=float, default=0.25)
    parser.add_argument("--region", help="Optional f5c region (chr:start-end). Same for both arms.")
    parser.add_argument("--resume", action="store_true", help="Resume stages only when all fingerprints and settings match.")
    parser.add_argument("--dry-run", action="store_true", help="Print commands without reading, copying, or calling patient data.")
    args = parser.parse_args()
    if args.threads < 1 or args.min_mapq < 0 or args.min_recalib_events < 1 or args.llr_threshold < 0:
        parser.error("Invalid numeric settings")
    if not 0 < args.cuda_mem_frac <= 1:
        parser.error("CUDA memory fraction must be in (0, 1]")
    args.out = args.out.resolve()
    out = args.out
    signal = out / "selected.blow5"
    reads = out / ("selected" + args.reads.suffix)
    executable = ROOT / "tools/f5c" / ("f5c_x86_64_linux_cuda" if args.cuda_device is not None else "f5c_x86_64_linux")
    slow5 = ROOT / "tools/slow5tools/slow5tools"
    converter = ROOT / "tools/pod5_utils/blue-crab"
    nuc = MODEL / "r10.4.1_400bps.nucleotide.9mer.f5c_v1.7.model"
    native = MODEL / "r10.4.1_400bps.cpg.9mer.f5c_v1.7.model"
    requant = MODEL / "r10.4.1_400bps.cpg.9mer.requant_replaced.model"
    command_common = [str(executable), "call-methylation", "-t", str(args.threads), "-K", "256", "-B", "2M", "--pore", "r10", "-r", str(reads), "-b", str(args.bam.resolve()), "-g", str(args.reference.resolve()), "--slow5", str(signal), "--min-mapq", str(args.min_mapq), "--secondary=no", "--min-recalib-events", str(args.min_recalib_events), "--kmer-model", str(nuc)]
    if args.cuda_device is not None:
        command_common += ["--cuda-dev-id", str(args.cuda_device), "--cuda-mem-frac", str(args.cuda_mem_frac)]
    if args.region:
        command_common += ["-w", args.region]
    plan = []
    if args.pod5:
        plan.append(("pod5_to_blow5", [str(converter), "p2s", str(args.pod5.resolve()), "-o", str(signal), "-p", "1", "-t", str(args.threads)], None))
    plan += [("signal_quickcheck", [str(slow5), "quickcheck", str(signal)], None), ("signal_stats", [str(slow5), "stats", str(signal)], out / "signal_stats.txt"), ("index", [str(executable), "index", "-t", str(args.threads), "--slow5", str(signal), str(reads)], None)]
    for arm, model in [("native_f5c", native), ("requant_replaced", requant)]:
        calls = out / (arm + ".read_groups.tsv")
        plan.append((arm + "_call", command_common + ["--meth-model", str(model)], calls))
        plan.append((arm + "_frequency", [str(executable), "meth-freq", "-i", str(calls), "-c", str(args.llr_threshold)], out / (arm + ".group_frequency.tsv")))
        plan.append((arm + "_split_frequency", [str(executable), "meth-freq", "-i", str(calls), "-c", str(args.llr_threshold), "-s"], out / (arm + ".site_frequency.tsv")))
    if args.dry_run:
        print("COPY read sequences into " + str(reads))
        if args.blow5:
            print("COPY raw BLOW5 into " + str(signal))
        for name, cmd, target in plan:
            print(name + ": " + shlex.join(cmd) + (" > " + shlex.quote(str(target)) if target else ""))
        return
    raw_input = args.pod5 or args.blow5
    for path in [raw_input, args.reads, args.bam, args.reference, Path(str(args.reference) + ".fai"), executable, slow5, converter, nuc, native, requant]:
        if not path.is_file():
            raise FileNotFoundError(path)
    if args.reads.suffix in [".gz", ".bgz"]:
        raise ValueError("Provide uncompressed selected-read FASTA/FASTQ")
    if not any(path.is_file() for path in [Path(str(args.bam) + ".bai"), args.bam.with_suffix(".bai"), Path(str(args.bam) + ".csi")]):
        raise FileNotFoundError("Existing BAM index is required; no source indexes will be written")
    if out == raw_input.resolve().parent or out == args.reads.resolve().parent:
        raise ValueError("Use a new output directory separate from source files")
    request = dict(inputs={"signal": describe(raw_input), "reads": describe(args.reads), "bam": describe(args.bam), "reference": describe(args.reference, digest=False), "reference_fai": describe(Path(str(args.reference) + ".fai"))}, models={"canonical": describe(nuc), "native_cpg": describe(native), "requant_cpg": describe(requant)}, tools={str(p.relative_to(ROOT)): sha(p) for p in [executable, slow5, converter]}, parameters={k: v for k, v in vars(args).items() if k not in ["out", "resume", "dry_run", "reads", "bam", "reference", "pod5", "blow5"]}, script_sha256=sha(Path(__file__)), semantics={"genomic_site_imputation": False, "prediction_unit": "CpG group within a read", "split_site_frequencies": "Group likelihood/label is shared across CpGs; not independent site likelihoods", "requant_mode": "full replacement of expected modified k-mer currents", "truth_available": False, "reference_digest": "FASTA path/size/mtime plus FAI SHA256; entire genome FASTA not rehashed"})
    request_path = out / "request.json"
    if out.exists() and any(out.iterdir()):
        if not args.resume or not request_path.is_file() or json.loads(request_path.read_text()) != request:
            raise ValueError("Nonempty output requires --resume and identical fingerprints/settings")
    out.mkdir(parents=True, exist_ok=True)
    atomic_json(request_path, request)
    ledger_path = out / "run_status.json"
    ledger = json.loads(ledger_path.read_text()) if ledger_path.exists() else dict(status="running", stages=[])
    ledger.update(status="running", started_at=datetime.now(timezone.utc).isoformat())
    atomic_json(ledger_path, ledger)
    for source, target in [(args.reads, reads)] + ([(args.blow5, signal)] if args.blow5 else []):
        if target.exists():
            if sha(source) != sha(target):
                raise ValueError("Existing local input copy differs: " + str(target))
        else:
            temp = target.with_suffix(target.suffix + ".tmp")
            shutil.copyfile(source, temp)
            temp.replace(target)
    done = {stage["name"] for stage in ledger["stages"] if stage.get("returncode") == 0}
    try:
        for name, command, target in plan:
            if name in done:
                if target and not target.is_file():
                    raise FileNotFoundError("Completed-stage output missing: " + str(target))
                continue
            print("Running " + name, flush=True)
            stage = dict(name=name, command=command, stdout=str(target) if target else None, started_at=datetime.now(timezone.utc).isoformat())
            started = time.monotonic()
            logfile = out / (name + ".log")
            with logfile.open("w") as log:
                if target:
                    temp = target.with_suffix(target.suffix + ".partial")
                    with temp.open("w") as stdout:
                        result = subprocess.run(command, stdout=stdout, stderr=log, env={**os.environ, **THREAD_ENV})
                    if result.returncode == 0:
                        temp.replace(target)
                else:
                    result = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, env={**os.environ, **THREAD_ENV})
            stage.update(returncode=result.returncode, seconds=time.monotonic() - started)
            ledger["stages"].append(stage)
            atomic_json(ledger_path, ledger)
            if result.returncode:
                raise RuntimeError(name + " failed; inspect " + str(logfile))
        ledger.update(status="complete", finished_at=datetime.now(timezone.utc).isoformat(), outputs={p.name: describe(p) for p in sorted(out.glob("*.tsv"))})
    except BaseException as exc:
        ledger.update(status="failed_or_interrupted", error=str(exc))
        raise
    finally:
        atomic_json(ledger_path, ledger)
    print("Matched native/ReQuant calling complete: " + str(out), flush=True)


if __name__ == "__main__":
    main()
