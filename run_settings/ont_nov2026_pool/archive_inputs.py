"""Preserve the eight libraries' instrument files and pooled raw signals in Paper."""
import csv
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import tempfile

from prepare_inputs import OUT, PAPER, RAW, SAMPLES, acquisition_copy, save, stamp, table


def hexdigest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def copy_verified(source, target, size, mtime):
    status = source.stat()
    if (status.st_size, status.st_mtime_ns) != (size, mtime):
        raise ValueError("Instrument file changed after intake: " + str(source))
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.is_symlink():
        raise ValueError("Expected a physical archive file: " + str(target))
    if target.exists():
        if not target.is_file() or target.stat().st_size != size:
            raise ValueError("Conflicting archive file: " + str(target))
        digest = hexdigest(source)
        if hexdigest(target) != digest:
            raise ValueError("Archive differs from the sequencer: " + str(target))
    else:
        digest = hashlib.sha256()
        with tempfile.TemporaryDirectory(dir=target.parent) as stage:
            staged = Path(stage) / target.name
            with source.open("rb") as src, staged.open("xb") as dst:
                while chunk := src.read(4 << 20):
                    dst.write(chunk)
                    digest.update(chunk)
                dst.flush()
                os.fsync(dst.fileno())
            digest = digest.hexdigest()
            if staged.stat().st_size != size or hexdigest(staged) != digest:
                raise ValueError("The copied file failed verification: " + str(target))
            staged.chmod(0o600)
            os.utime(staged, ns=(status.st_atime_ns, mtime))
            staged.replace(target)
    final = source.stat()
    if (status.st_dev, status.st_ino, status.st_size, status.st_mtime_ns, status.st_ctime_ns) != (
            final.st_dev, final.st_ino, final.st_size, final.st_mtime_ns, final.st_ctime_ns):
        raise ValueError("Instrument file changed during transfer: " + str(source))
    return digest


def use_paper_copy(alias, original, target):
    relative = os.path.relpath(target, alias.parent)
    if alias.is_symlink() and os.readlink(alias) == relative:
        return
    if not alias.is_symlink() or alias.resolve() not in {original, target}:
        raise ValueError("Unexpected pooled input link: " + str(alias))
    with tempfile.TemporaryDirectory(dir=alias.parent) as stage:
        replacement = Path(stage) / alias.name
        replacement.symlink_to(relative)
        replacement.replace(alias)


def verified_signals():
    import pod5

    signals = []
    for sample in SAMPLES:
        path = RAW / sample / "pod5_pass" / (sample + ".pod5")
        parent_ids = OUT / "parent_ids" / (sample + ".txt")
        receipt = json.loads((OUT / "signal" / (sample + ".json")).read_text())
        if path.is_symlink() or path.stat().st_size != receipt["output_bytes"] or hexdigest(parent_ids) != receipt["id_list_sha256"]:
            raise ValueError("Invalid pooled raw-signal receipt: " + sample)
        wanted = set(parent_ids.read_text().splitlines())
        with pod5.Reader(path) as reader:
            found = reader.read_ids
        if len(found) != len(wanted) or set(found) != wanted or receipt["available"] != len(found):
            raise ValueError("Pooled POD5 differs from the barcode-assigned parent reads: " + sample)
        signals.append(dict(sample=sample, molecules=len(found), **stamp(path)))
    return signals


def archive():
    pool = json.loads((OUT / "pooled_inputs.json").read_text())
    for key in ("specimens", "data", "counts"):
        if pool[key] != stamp(pool[key]["path"]):
            raise ValueError("The registered intake table changed: " + key)
    with (OUT / "specimens.tsv").open() as handle:
        specimens = {r["sample"]: r for r in csv.DictReader(handle, delimiter="\t")}
    runs = {r["run"]: Path(r["summary"]).parent for r in pool["runs"]}
    if set(specimens) != set(SAMPLES) or len(runs) != 2:
        raise ValueError("Expected the registered eight libraries and two acquisitions")
    jobs = []
    groups = set()
    kinds = {"pod5_pass", "fastq_pass", "bam_pass"}
    with (OUT / "raw_files.tsv").open() as handle:
        for row in csv.DictReader(handle, delimiter="\t"):
            sid, run, kind, barcode = (row[k] for k in ("sample", "run", "kind", "barcode"))
            if specimens[sid]["barcode"] != barcode or specimens[sid]["position"] != row["position"] or kind not in kinds:
                raise ValueError("Unexpected barcode, position or file kind for " + sid)
            if row["source_folder"] == "mixed" and kind == "pod5_pass":
                # Study molecules from mixed bins are already in each verified, sample-specific pooled POD5.
                continue
            src = Path(row["source"])
            if src.parent != runs[run] / kind / barcode or row["source_folder"] != barcode:
                raise ValueError("Source is outside the registered acquisition barcode: " + str(src))
            target = acquisition_copy(run, kind, barcode, src.name)
            alias = (OUT / "signal_inputs" / sid if kind == "pod5_pass" else RAW / sid / kind) / src.name
            if alias != Path(row["pooled_path"]):
                raise ValueError("Unexpected pooled path: " + str(alias))
            jobs.append((row, src, target, alias))
            groups.add((sid, run, kind))
    expected = {(sid, run, kind) for sid in SAMPLES for run in runs for kind in kinds}
    if groups != expected or len({target for _, _, target, _ in jobs}) != len(jobs):
        raise ValueError("The acquisition inventory is incomplete or contains duplicate files")
    space = sum(int(row["bytes"]) for row, _, target, _ in jobs if not target.exists())
    if shutil.disk_usage(PAPER / "raw_data").free < space:
        raise OSError("Insufficient space for the instrument archive")
    rows = []
    for index, (row, src, target, alias) in enumerate(jobs, 1):
        digest = copy_verified(src, target, int(row["bytes"]), int(row["mtime_ns"]))
        use_paper_copy(alias, src, target)
        rows.append(dict(sample=row["sample"], position=row["position"], barcode=row["barcode"], run=row["run"],
                         kind=row["kind"], source=str(src), paper_file=str(target.relative_to(PAPER)),
                         pooled_path=str(alias.relative_to(PAPER)), bytes=int(row["bytes"]), sha256=digest))
        if index % 100 == 0:
            print(f"Verified {index}/{len(jobs)} instrument files", flush=True)
    signals = verified_signals()
    manifest = OUT / "paper_raw_files.tsv"
    table(manifest, rows)
    save(OUT / "paper_raw_archive.json", dict(samples=list(SAMPLES), manifest=stamp(manifest), runs=sorted(runs),
         file_count=len(rows), instrument_bytes=sum(r["bytes"] for r in rows), signal=signals,
         pooled_molecules=sum(s["molecules"] for s in signals)))
    print(f"Verified {len(rows)} instrument files and {len(signals)} pooled POD5 files.", flush=True)


if __name__ == "__main__":
    with (OUT / ".raw_archive.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        archive()

