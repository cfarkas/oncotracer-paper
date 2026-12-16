#!/usr/bin/env python3
"""Move Figure 4's public methylome downloads, verify bytes, then resume collection.

Each source becomes a link only after the destination is durable and its SHA256
matches the copied source and, when present, the download/archive catalog.
An interrupted run resumes from the manifest and per-file ledger.
"""
from pathlib import Path
import argparse
import concurrent.futures
import datetime
import fcntl
import hashlib
import json
import os
import shutil
import signal
import sqlite3
import subprocess
import threading
import sys
import time

PAPER = Path(__file__).resolve().parents[2]
BASE = PAPER / "Fig4/blood_menet"
DEFAULT_DESTINATION = Path("LocalDiskc8b758b334f7610f/Fig4_methylome_data")
ROOT_NAMES = [
    "Fig4/raw_data/blood_methylomes_1TB",
    "Fig4/raw_data/single_cell_methylomes",
    "Fig4/raw_data/methylome_atlases",
    "Supp3/raw_data/MEnet",
    "Fig4/raw_data/additional_methods",
    "Fig4/raw_data/celfie_ish",
    "Fig4/raw_data/refinement_screen",
]
BLOCK = 8 * 1024**2
STOP = False


def now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def atomic_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("w") as f:
        json.dump(data, f, indent=2)
        f.write("\n")
        f.flush()
        os.fsync(f.fileno())
    tmp.replace(path)


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        while data := f.read(BLOCK):
            if STOP:
                raise InterruptedError("Migration stop requested")
            h.update(data)
    return h.hexdigest()


def fsync_dir(path):
    fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def source_identity(path):
    s = Path(path).stat()
    return s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns


def connect_ledger(path):
    c = sqlite3.connect(path, timeout=60)
    c.row_factory = sqlite3.Row
    c.execute("PRAGMA journal_mode=WAL")
    c.execute("""CREATE TABLE IF NOT EXISTS transfers(
        source TEXT PRIMARY KEY, target TEXT, bytes INTEGER, sha256 TEXT,
        target_mtime_ns INTEGER, state TEXT, completed_at TEXT)""")
    return c


def record(c, src, dst, size, sha, state):
    with c:
        c.execute("INSERT OR REPLACE INTO transfers VALUES(?,?,?,?,?,?,?)",
                  (str(src), str(dst), size, sha, dst.stat().st_mtime_ns, state, now()))


def replace_with_link(src, dst):
    link = src.with_name(src.name + ".migration-link")
    if link.exists() or link.is_symlink():
        if not link.is_symlink() or os.readlink(link) != str(dst):
            raise ValueError("Unexpected temporary link: " + str(link))
        link.unlink()
    link.symlink_to(dst)
    os.replace(link, src)
    fsync_dir(src.parent)


def transfer_file(entry, c, reserve_free=0, progress=None):
    """Never unlink the source on a checksum mismatch or partial transfer."""
    src, dst = Path(entry["source"]), Path(entry["target"])
    expected = entry.get("sha256")
    previous = c.execute("SELECT * FROM transfers WHERE source=?", (str(src),)).fetchone()
    dst.parent.mkdir(parents=True, exist_ok=True)
    if src.is_symlink() or src.resolve() == dst.resolve():
        if not previous or src.resolve() != dst.resolve() or not dst.is_file():
            raise ValueError("Unrecognized migrated file link: " + str(src))
        if dst.stat().st_size != previous["bytes"]:
            raise ValueError("Migrated destination size changed: " + str(dst))
        if dst.stat().st_mtime_ns != previous["target_mtime_ns"]:
            if digest(dst) != previous["sha256"]:
                raise ValueError("Migrated destination checksum changed: " + str(dst))
        if previous["state"] != "linked":
            record(c, src, dst, previous["bytes"], previous["sha256"], "linked")
        return previous["bytes"]
    before = source_identity(src)
    if before[2] != entry["bytes"]:
        raise ValueError("Source size changed since migration plan: " + str(src))
    if dst.is_symlink():
        raise ValueError("Destination is unexpectedly a symlink: " + str(dst))
    if dst.exists():
        source_hash = digest(src)
        if expected and source_hash != expected:
            raise ValueError("Source disagrees with catalog: " + str(src))
        if dst.stat().st_size != before[2] or digest(dst) != source_hash:
            raise ValueError("Existing destination differs; both files preserved: " + str(dst))
    else:
        if shutil.disk_usage(dst.parent).free < reserve_free + before[2]:
            raise ValueError("Destination free-space reserve reached")
        part = dst.with_name(dst.name + ".migration-part")
        if part.is_symlink():
            raise ValueError("Temporary destination is a symlink")
        h = hashlib.sha256()
        copied = 0
        with src.open("rb") as incoming, part.open("wb") as outgoing:
            while data := incoming.read(BLOCK):
                if STOP:
                    raise InterruptedError("Migration stop requested")
                h.update(data)
                outgoing.write(data)
                copied += len(data)
                if progress:
                    progress(copied)
            outgoing.flush()
            os.fsync(outgoing.fileno())
        source_hash = h.hexdigest()
        if expected and source_hash != expected:
            raise ValueError("Source disagrees with catalog; source retained: " + str(src))
        if digest(part) != source_hash:
            raise ValueError("Destination SHA256 mismatch; source retained: " + str(src))
        shutil.copystat(src, part)
        with part.open("rb") as f:
            os.fsync(f.fileno())
        part.replace(dst)
        fsync_dir(dst.parent)
    if source_identity(src) != before:
        raise ValueError("Source changed during transfer; source retained: " + str(src))
    record(c, src, dst, before[2], source_hash, "verified")
    replace_with_link(src, dst)
    record(c, src, dst, before[2], source_hash, "linked")
    return before[2]


def mapped_link(path, roots):
    resolved = path.resolve()
    for src, dst in roots:
        if resolved.is_relative_to(src):
            return dst / resolved.relative_to(src)
    return resolved


def build_plan(destination):
    roots = [(PAPER / name, destination / name) for name in ROOT_NAMES]
    identities = {}
    with sqlite3.connect(BASE / "collection.sqlite") as db:
        db.row_factory = sqlite3.Row
        for r in db.execute("SELECT destination,bytes,sha256 FROM files WHERE status IN ('downloaded','reused_existing')"):
            identities[r["destination"]] = (r["bytes"], r["sha256"])
        for r in db.execute("SELECT archive_path,archive_bytes,archive_sha256 FROM archives WHERE state IN ('verified','restored')"):
            identities[r["archive_path"]] = (r["archive_bytes"], r["archive_sha256"])
    entries, links = [], []
    for src, dst in roots:
        if src.is_symlink():
            if src.resolve() != dst.resolve():
                raise ValueError("Root already points elsewhere: " + str(src))
            continue
        for directory, dirs, files in os.walk(src, followlinks=False):
            for name in dirs + files:
                p = Path(directory) / name
                target = dst / p.relative_to(src)
                if p.is_symlink():
                    links.append(dict(source=str(p), target=str(target),
                                      link=str(mapped_link(p, roots))))
            for name in files:
                p = Path(directory) / name
                if p.is_symlink():
                    continue
                size, sha = identities.get(str(p), (p.stat().st_size, None))
                entries.append(dict(source=str(p), target=str(dst / p.relative_to(src)),
                                    bytes=size, sha256=sha,
                                    source_blocks=p.stat().st_blocks * 512))
    return dict(created_at=now(), destination=str(destination),
                roots=[dict(source=str(a), target=str(b)) for a, b in roots],
                files=entries, original_links=links,
                payload_bytes=sum(x["bytes"] for x in entries),
                source_allocated_bytes=sum(x["source_blocks"] for x in entries))


def collapse_root(src, dst):
    """Only the already-verified per-file links remain in the source tree."""
    backup = src.with_name(src.name + ".migrated-links")
    if not src.exists() and backup.is_dir():
        src.symlink_to(dst, target_is_directory=True)
    if not src.is_symlink():
        for root, dirs, files in os.walk(src, followlinks=False):
            for name in files:
                if not (Path(root) / name).is_symlink():
                    raise ValueError("Unmoved file remains: " + str(Path(root) / name))
        if backup.exists():
            raise ValueError("Unexpected previous source tree: " + str(backup))
        src.rename(backup)
        try:
            src.symlink_to(dst, target_is_directory=True)
        except BaseException:
            backup.rename(src)
            raise
        fsync_dir(src.parent)
    if src.resolve() != dst.resolve():
        raise ValueError("Root destination differs")
    if backup.exists():
        for root, dirs, files in os.walk(backup, followlinks=False):
            for name in files:
                if not (Path(root) / name).is_symlink():
                    raise ValueError("Refusing to remove remaining regular source file")
        shutil.rmtree(backup)



def live_collector(destination):
    path = BASE / "collection_launch.json"
    if not path.exists():
        return None
    launch = json.loads(path.read_text())
    pid = launch.get("pid")
    proc = Path(f"/proc/{pid}/cmdline")
    if not proc.exists() or b"gather_blood_methylomes.py" not in proc.read_bytes():
        return None
    with sqlite3.connect(BASE / "collection.sqlite") as db:
        saved = db.execute("SELECT value FROM settings WHERE name='raw_directory'").fetchone()
    if not saved or Path(saved[0]) != destination / "Fig4/raw_data/blood_methylomes_1TB":
        raise ValueError("A collector is running against a different storage location")
    return launch


def start_collector(destination, audit, args, locks):
    raw = destination / "Fig4/raw_data/blood_methylomes_1TB"
    raw.mkdir(parents=True, exist_ok=True)
    old = PAPER / "Fig4/raw_data/blood_methylomes_1TB"
    # Only unfinished, absent objects get a new physical destination. Frozen
    # completed inputs retain their logical Figure 4 paths and original hashes.
    with sqlite3.connect(BASE / "collection.sqlite") as db:
        rows = db.execute("""SELECT url,destination,accession FROM files
            WHERE status IN ('queued','budget_deferred','disk_deferred','download_failed','existing_pending')""").fetchall()
        for url, name, accession in rows:
            source = Path(name)
            if not source.is_relative_to(old):
                continue
            if source.exists() or Path(str(source) + ".part").exists():
                raise ValueError("Unfinished payload requires explicit partial recovery before relocation: " + name)
            db.execute("UPDATE files SET destination=? WHERE url=?",
                       (str(raw / source.relative_to(old)), url))
        db.execute("INSERT OR REPLACE INTO settings VALUES('raw_directory',?)", (str(raw),))
    command = [sys.executable, "-u", str(PAPER / "Fig4/scripts/gather_blood_methylomes.py"),
               "--raw-dir", str(raw), "--series-file", str(audit / "resume_series.txt"),
               "--max-bytes", str(args.max_bytes), "--reserve-free-bytes", str(args.reserve_free_bytes),
               "--verify-existing", "size", "--retry-failed", "--exclude-companions",
               "--archive-7z", "--clean-failed", "--archive-threads", "4", "--workers", "4"]
    for lock in locks:
        if Path(lock.name).name != ".migration.lock":
            lock.close()
    log = BASE / "logs/collection_disk4.log"
    with log.open("ab", buffering=0) as out:
        child = subprocess.Popen(command, cwd=PAPER, stdin=subprocess.DEVNULL,
                                 stdout=out, stderr=subprocess.STDOUT,
                                 start_new_session=True, close_fds=True)
    launch = dict(pid=child.pid, started_at=now(), command=command, log=str(log),
                  migration_audit=str(audit), resume_scope="existing_series",
                  physical_raw_directory=str(raw))
    atomic_json(BASE / "collection_launch.json", launch)
    print("Resumed missing downloads directly on disk4; collector PID", child.pid, flush=True)
    return launch


def main():
    global STOP
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--destination", type=Path, default=DEFAULT_DESTINATION)
    parser.add_argument("--resume-collector", action="store_true")
    parser.add_argument("--copy-workers", type=int, default=2)
    parser.add_argument("--max-bytes", type=int, default=2_000_000_000_000)
    parser.add_argument("--reserve-free-bytes", type=int, default=2_000_000_000_000)
    args = parser.parse_args()
    destination = args.destination.absolute()
    destination.mkdir(parents=True, exist_ok=True)
    if destination.is_relative_to(PAPER):
        raise ValueError("Destination must be outside the paper input disk")
    def stop(signum, frame):
        global STOP
        STOP = True
    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    if args.copy_workers < 1 or args.copy_workers > 4:
        raise ValueError("Use 1-4 migration workers")
    locks = []
    lock = (BASE / ".migration.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    locks.append(lock)
    active_collector = live_collector(destination)
    if active_collector is None:
        for name in [".collector.lock", ".archive.lock"]:
            lock = (BASE / name).open("a")
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            locks.append(lock)
    audit = BASE / "provenance/storage_migration_20261120"
    audit.mkdir(parents=True, exist_ok=True)
    plan_path = audit / "plan.json"
    if plan_path.exists():
        plan = json.loads(plan_path.read_text())
        if Path(plan["destination"]) != destination:
            raise ValueError("Saved migration destination differs")
    else:
        with sqlite3.connect(BASE / "collection.sqlite") as db:
            with sqlite3.connect(audit / "collection_before.sqlite") as backup:
                db.backup(backup)
            accessions = [r[0] for r in db.execute(
                "SELECT DISTINCT accession FROM files WHERE status IN ('downloaded','archived','reused_existing') ORDER BY accession")]
        (audit / "resume_series.txt").write_text("\n".join(accessions) + "\n")
        for name in ["collection_launch.json", "collection_policy.json", "collection_status.json"]:
            if (BASE / name).exists():
                shutil.copy2(BASE / name, audit / name)
        plan = build_plan(destination)
        atomic_json(plan_path, plan)
    if args.resume_collector and active_collector is None:
        active_collector = start_collector(destination, audit, args, locks)
    ledger = connect_ledger(audit / "transfers.sqlite")
    row = ledger.execute("SELECT COUNT(*),COALESCE(SUM(bytes),0) FROM transfers WHERE state='linked'").fetchone()
    counts = dict(files=row[0], bytes=row[1])
    started = time.monotonic()
    start_bytes = counts["bytes"]
    last_progress = [0.0]
    progress_lock = threading.RLock()
    state = dict(state="moving", started_at=now(), destination=str(destination),
                 planned_files=len(plan["files"]), planned_bytes=plan["payload_bytes"],
                 planned_source_allocated_bytes=plan["source_allocated_bytes"],
                 plan=str(plan_path), ledger=str(audit / "transfers.sqlite"),
                 collector_pid=active_collector["pid"] if active_collector else None,
                 copy_workers=args.copy_workers)
    def update(current=None, copied=0, force=False):
        with progress_lock:
            _update(current, copied, force)
    def _update(current=None, copied=0, force=False):
        elapsed = time.monotonic() - started
        if not force and elapsed - last_progress[0] < 10:
            return
        state.update(updated_at=now(), completed_files=counts["files"],
                     source_payload_bytes_relocated=counts["bytes"],
                     current_file=current, current_file_bytes_copied=copied,
                     elapsed_seconds=round(elapsed, 1))
        rate = (counts["bytes"] - start_bytes + copied) / max(elapsed, 1)
        state["throughput_MB_s"] = round(rate / 1e6, 2)
        state["estimated_remaining_seconds"] = round((plan["payload_bytes"] - counts["bytes"] - copied) / rate) if rate else None
        atomic_json(BASE / "storage_migration_status.json", state)
        last_progress[0] = elapsed
    try:
        update(force=True)
        def transfer(entry):
            if STOP:
                raise InterruptedError("Migration stop requested")
            db = connect_ledger(audit / "transfers.sqlite")
            try:
                previous = db.execute("SELECT state FROM transfers WHERE source=?", (entry["source"],)).fetchone()
                size = transfer_file(entry, db, args.reserve_free_bytes,
                                     lambda n: update(entry["source"], n))
                return size, not previous or previous["state"] != "linked", entry["source"]
            finally:
                db.close()
        # Completed moves can be invoked again to resume compression. Some
        # originals may already have been retired into verified 7z archives.
        # Their relocation ledger remains valid; do not try to copy them again.
        already_relocated = all(
            Path(root["source"]).is_symlink()
            and Path(root["source"]).resolve() == Path(root["target"]).resolve()
            for root in plan["roots"])
        entries = [] if already_relocated else plan["files"]
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.copy_workers) as pool:
            futures = [pool.submit(transfer, entry) for entry in entries]
            try:
                for future in concurrent.futures.as_completed(futures):
                    size, newly_moved, name = future.result()
                    with progress_lock:
                        if newly_moved:
                            counts["files"] += 1
                            counts["bytes"] += size
                    update(name)
            except BaseException:
                STOP = True
                for future in futures:
                    future.cancel()
                raise
        for link in plan["original_links"]:
            target = Path(link["target"])
            target.parent.mkdir(parents=True, exist_ok=True)
            if target.exists() or target.is_symlink():
                if not target.is_symlink() or os.readlink(target) != link["link"]:
                    raise ValueError("Existing companion link differs: " + str(target))
            else:
                target.symlink_to(link["link"])
        for root in plan["roots"]:
            Path(root["target"]).mkdir(parents=True, exist_ok=True)
            collapse_root(Path(root["source"]), Path(root["target"]))
        state.update(state="migration_complete", completed_at=now(),
                     checksum_policy="SHA256 verified at destination before each source was replaced by a link")
        update(force=True)
        atomic_json(BASE / "storage_location.json",
                    dict(updated_at=now(), physical_root=str(destination), roots=plan["roots"],
                         audit=str(audit), original_payload_budget=args.max_bytes))
        if args.resume_collector and live_collector(destination) is None:
            # Downloads may finish before the last source directory moves.
            # Start another pass now that previously skipped links are regular
            # files, so compression cannot silently finish too early.
            for name in [".collector.lock", ".archive.lock"]:
                lock = (BASE / name).open("a")
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                locks.append(lock)
            active_collector = start_collector(destination, audit, args, locks)
        if active_collector:
            current_collector = live_collector(destination)
            state.update(state="migration_complete",
                         collector_pid=current_collector["pid"] if current_collector else None,
                         collector_state_at_completion="running" if current_collector else "not_running",
                         collector_log=active_collector["log"])
            update(force=True)
            print("Migration verified; collector status recorded separately", now(), flush=True)
        print(json.dumps(state, indent=2))
    except BaseException as exc:
        state.update(state="interrupted" if isinstance(exc, InterruptedError) else "failed",
                     error=repr(exc))
        update(force=True)
        raise
    finally:
        ledger.close()
        for lock in locks:
            if not lock.closed:
                lock.close()


if __name__ == "__main__":
    main()
