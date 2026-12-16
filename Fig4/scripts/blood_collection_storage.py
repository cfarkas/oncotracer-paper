"""Lossless 7-Zip storage and scoped cleanup for the methylome collector.

Completed reference files outside the new collection are never compacted.
A verified archive replaces a payload only after an exact SHA256 round trip.
"""
from pathlib import Path
import contextlib
import fcntl
import hashlib
import json
import os
import re
import shutil
import subprocess
import tempfile
import time

SCHEMA = """
CREATE TABLE IF NOT EXISTS archives(
 url TEXT PRIMARY KEY, source_path TEXT, source_bytes INTEGER, source_sha256 TEXT,
 archive_path TEXT, archive_bytes INTEGER, archive_sha256 TEXT, member TEXT,
 state TEXT, error TEXT, receipt_path TEXT, verified_at TEXT);
CREATE TABLE IF NOT EXISTS cleanup_events(
 id INTEGER PRIMARY KEY AUTOINCREMENT, time TEXT, url TEXT, path TEXT,
 bytes INTEGER, action TEXT, reason TEXT, previous_error TEXT);
"""
PACKED = (".gz", ".bz2", ".zip", ".7z", ".xz", ".zst", ".rar")


def migrate(c):
    c.executescript(SCHEMA)


class Storage:
    def __init__(self, collection, args):
        self.c = collection
        self.args = args
        self.exe = shutil.which("7zz") or shutil.which("7z") or shutil.which("7za")
        self.threads = getattr(args, "archive_threads", 4)
        self.level = getattr(args, "archive_level", 3)
        self.min_bytes = getattr(args, "archive_min_bytes", 10 * 1024**2)
        self.min_saving = getattr(args, "archive_min_saving", .05)
        self.free_reserve = getattr(args, "reserve_free_bytes", 500_000_000_000)
        self.runtime = None
        if getattr(args, "archive_7z", False) or getattr(args, "restore_archive", None):
            if not self.exe:
                raise FileNotFoundError("7-Zip is required: install 7z or 7zz")
            result = subprocess.run([self.exe], capture_output=True, text=True, check=True)
            self.runtime = next((s for s in result.stdout.splitlines() if "7-Zip" in s), result.stdout[:200])

    @contextlib.contextmanager
    def _lock(self):
        self.c.BASE.mkdir(parents=True, exist_ok=True)
        with (self.c.BASE / ".archive.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            yield

    def _sync(self, path):
        with Path(path).open("rb") as f:
            os.fsync(f.fileno())
        fd = os.open(Path(path).parent, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)

    def _safe(self, path, roots):
        p = Path(path)
        if p.is_symlink():
            raise ValueError("Refusing a symlink: " + str(p))
        resolved = p.resolve()
        if not any(resolved.is_relative_to(Path(r).resolve()) for r in roots):
            raise ValueError("Path outside collection storage: " + str(p))
        return p

    def _cleanup_event(self, url, path, size, action, reason, error=""):
        with self.c.connect() as db:
            db.execute("INSERT INTO cleanup_events(time,url,path,bytes,action,reason,previous_error) VALUES(?,?,?,?,?,?,?)",
                       (self.c.now(), url, str(path), size, action, reason, error))

    def clean_failed(self, url=None, metadata=False):
        """Only terminal-failure .part files; never completed payloads or active work."""
        roots = [self.c.RAW, self.c.ROOT / "raw_data/single_cell_methylomes",
                 self.c.ROOT / "raw_data/methylome_atlases"]
        with self.c.connect() as db:
            query = "SELECT * FROM files WHERE status='download_failed'"
            rows = list(db.execute(query + (" AND url=?" if url else ""), (url,) if url else ()))
        removed = freed = 0
        for row in rows:
            part = Path(row["destination"] + ".part")
            try:
                self._safe(part, roots)
                if part.exists():
                    if not part.is_file():
                        raise ValueError("Failed partial is not a regular file")
                    size = part.stat().st_size
                    part.unlink()
                    self._cleanup_event(row["url"], part, size, "removed", "terminal_download_failure", row["error"])
                    removed += 1
                    freed += size
                with self.c.connect() as db:
                    db.execute("UPDATE files SET reserved_bytes=0 WHERE url=? AND status='download_failed'", (row["url"],))
            except (OSError, ValueError) as exc:
                self._cleanup_event(row["url"], part, 0, "blocked", str(exc), row["error"])
        if metadata:
            with self.c.connect() as db:
                failed = list(db.execute("SELECT accession,status,error FROM series WHERE status IN ('metadata_failed','screened')"))
            for row in failed:
                if not re.fullmatch(r"GSE[0-9]+", row["accession"]):
                    continue
                part = self.c.BASE / "metadata" / (row["accession"] + "_family.soft.part")
                if row["status"] == "screened" and not part.with_suffix(".gz").is_file():
                    continue
                try:
                    self._safe(part, [self.c.BASE / "metadata"])
                    if part.is_file():
                        size = part.stat().st_size
                        part.unlink()
                        self._cleanup_event(row["accession"], part, size, "removed", "terminal_metadata_failure" if row["status"]=="metadata_failed" else "obsolete_partial_after_verified_metadata_retrieval", row["error"])
                        removed += 1
                        freed += size
                except (OSError, ValueError) as exc:
                    self._cleanup_event(row["accession"], part, 0, "blocked", str(exc), row["error"])
        if removed:
            print("Removed failed partials:", removed, "files;", freed, "bytes; error records retained", flush=True)
        return dict(removed_files=removed, freed_bytes=freed)

    def _run(self, argv, cwd=None):
        with tempfile.TemporaryFile() as log:
            p = subprocess.Popen(argv, cwd=cwd, stdout=log, stderr=subprocess.STDOUT)
            try:
                while p.poll() is None:
                    if self.c.STOP.wait(.1):
                        p.terminate()
                        raise InterruptedError("Collector stopping")
                log.seek(0)
                text = log.read().decode(errors="replace")
                if p.returncode:
                    raise RuntimeError("7-Zip failed: " + text[-3000:])
            finally:
                if p.poll() is None:
                    p.terminate()
                    try:
                        p.wait(timeout=5)
                    except subprocess.TimeoutExpired:
                        p.kill()
                        p.wait()

    def _stream_member(self, archive, member, output=None):
        """Extract one literal member to a stream, never to an archive-supplied path."""
        h = hashlib.sha256()
        count = 0
        with tempfile.TemporaryFile() as err:
            p = subprocess.Popen([self.exe, "x", "-so", "-bd", "-bb0", "-spd",
                                  str(archive), "--", member],
                                 stdout=subprocess.PIPE, stderr=err)
            try:
                while True:
                    if self.c.STOP.is_set():
                        raise InterruptedError("Collector stopping")
                    block = p.stdout.read(4 * 1024**2)
                    if not block:
                        break
                    h.update(block)
                    count += len(block)
                    if output is not None:
                        output.write(block)
                code = p.wait()
                if code:
                    err.seek(0)
                    raise RuntimeError("7-Zip extraction failed: " + err.read().decode(errors="replace")[-2000:])
            finally:
                p.stdout.close()
                if p.poll() is None:
                    p.terminate()
                    try:
                        p.wait(timeout=5)
                    except subprocess.TimeoutExpired:
                        p.kill()
                        p.wait()
        return count, h.hexdigest()

    def _state(self, url, **values):
        with self.c.connect() as db:
            db.execute("UPDATE archives SET " + ",".join(k + "=?" for k in values) + " WHERE url=?",
                       (*values.values(), url))

    def next_archive(self):
        with self.c.connect() as db:
            rows = db.execute("""
                SELECT f.* FROM files f LEFT JOIN archives a ON a.url=f.url
                WHERE f.status='downloaded' AND f.bytes>=?
                  AND (a.url IS NULL OR a.state='pending')
                ORDER BY f.completed_at,f.url
            """, (self.min_bytes,))
            for r in rows:
                path = Path(r["destination"])
                # During a live move, per-file links protect the old figure paths.
                # Compress them only after the complete directory has moved.
                if path.is_symlink():
                    continue
                if not path.resolve().is_relative_to(self.c.RAW.resolve()):
                    continue
                if path.name.lower().endswith(PACKED):
                    continue
                return dict(r)
        return None

    def _verify_receipt(self, r):
        archive = self._safe(r["archive_path"], [self.c.RAW])
        if not archive.is_file() or archive.stat().st_size != r["archive_bytes"] or self.c.sha(archive) != r["archive_sha256"]:
            raise ValueError("Verified archive identity changed: " + str(archive))
        receipt = json.loads(Path(r["receipt_path"]).read_text())
        if receipt["original"]["sha256"] != r["source_sha256"] or receipt["archive"]["sha256"] != r["archive_sha256"]:
            raise ValueError("Archive receipt and catalogue disagree")
        return archive

    def _retire_source(self, r):
        """Receipt is durable before removing the exact verified original."""
        self._verify_receipt(r)
        source = self._safe(r["source_path"], [self.c.RAW])
        if source.exists():
            if source.stat().st_size != r["source_bytes"] or self.c.sha(source) != r["source_sha256"]:
                raise ValueError("Original changed; leaving it in place")
            source.unlink()
        with self.c.connect() as db:
            db.execute("UPDATE files SET status='archived' WHERE url=? AND status='downloaded'", (r["url"],))
        # reserved_bytes remains the original payload size: compression does not
        # silently enlarge the configured download budget.

    def recover(self):
        with self._lock():
            self._recover()

    def _recover(self):
        with self.c.connect() as db:
            rows = [dict(r) for r in db.execute("SELECT * FROM archives WHERE state IN ('compressing','verified')")]
        for r in rows:
            if r["state"] == "verified":
                with self.c.connect() as db:
                    status = db.execute("SELECT status FROM files WHERE url=?", (r["url"],)).fetchone()[0]
                if status == "downloaded":
                    self._retire_source(r)
                continue
            source = self._safe(r["source_path"], [self.c.RAW])
            archive = self._safe(r["archive_path"], [self.c.RAW])
            part = archive.with_name(archive.name + ".part")
            if not source.is_file():
                raise ValueError("Interrupted archive has no original: " + str(source))
            if archive.exists():
                # A complete archive may have been renamed just before a crash;
                # a full round trip is repeated before it is ever adopted.
                self._state(r["url"], state="pending", error="Rechecking interrupted archive")
            else:
                if part.exists():
                    self._safe(part, [self.c.RAW]).unlink()
                self._state(r["url"], state="pending", error="Interrupted compression; original retained")

    def archive_one(self, row):
        with self._lock():
            return self._archive_one(row)

    def _archive_one(self, row):
        source = self._safe(row["destination"], [self.c.RAW])
        archive = source.with_name(source.name + ".7z")
        part = archive.with_name(archive.name + ".part")
        receipt_path = archive.with_name(archive.name + ".json")
        existing = None
        with self.c.connect() as db:
            old = db.execute("SELECT * FROM archives WHERE url=?", (row["url"],)).fetchone()
            existing = dict(old) if old else None
        if not source.is_file():
            raise FileNotFoundError(source)
        if source.stat().st_size != row["bytes"] or self.c.sha(source) != row["sha256"]:
            raise ValueError("Completed source identity changed: " + str(source))
        if archive.exists() and existing is None:
            raise ValueError("Untracked archive exists; refusing to overwrite " + str(archive))
        if shutil.disk_usage(self.c.RAW).free < self.free_reserve + row["bytes"] + 64 * 1024**2:
            with self.c.connect() as db:
                db.execute("INSERT OR REPLACE INTO archives VALUES(?,?,?,?,?,?,?,?,?,?,?,?)",
                           (row["url"], str(source), row["bytes"], row["sha256"], str(archive),
                            None, None, source.name, "deferred_disk", "Working-space reserve", str(receipt_path), None))
            return False
        with self.c.connect() as db:
            db.execute("INSERT OR REPLACE INTO archives VALUES(?,?,?,?,?,?,?,?,?,?,?,?)",
                       (row["url"], str(source), row["bytes"], row["sha256"], str(archive),
                        None, None, source.name, "compressing", "", str(receipt_path), None))
        try:
            target = archive if archive.exists() else part
            command = [self.exe, "a", "-t7z", "-m0=lzma2", "-mx=" + str(self.level),
                       "-md=32m", "-mmt=" + str(self.threads), "-ms=off", "-sse",
                       "-y", "-bd", "-bb0", "-spd", str(part), "--", source.name]
            if target == part:
                if part.exists():
                    self._safe(part, [self.c.RAW]).unlink()
                self._run(command, cwd=source.parent)
            size = target.stat().st_size
            if size >= row["bytes"] * (1 - self.min_saving):
                target.unlink()
                self._state(row["url"], state="skipped_not_smaller", archive_bytes=size,
                            error="Less than required space saving; original retained")
                return False
            self._run([self.exe, "t", "-bd", "-bb0", str(target)])
            count, digest = self._stream_member(target, source.name)
            if count != row["bytes"] or digest != row["sha256"]:
                raise ValueError("7-Zip round-trip SHA256 mismatch; original retained")
            archive_digest = self.c.sha(target)
            if target == part:
                part.replace(archive)
            receipt = dict(status="verified_lossless", verified_at=self.c.now(),
                           original=dict(path=str(source), bytes=row["bytes"], sha256=row["sha256"]),
                           archive=dict(path=str(archive), bytes=size, sha256=archive_digest, member=source.name),
                           extracted_sha256=digest, extracted_bytes=count, seven_zip_test_passed=True,
                           runtime=self.runtime, compression_command=command,
                           original_download_url=row["url"])
            self.c.write_json(receipt_path, receipt)
            self._sync(archive)
            self._sync(receipt_path)
            self._state(row["url"], state="verified", archive_bytes=size, archive_sha256=archive_digest,
                        verified_at=receipt["verified_at"], error="")
            with self.c.connect() as db:
                verified = dict(db.execute("SELECT * FROM archives WHERE url=?", (row["url"],)).fetchone())
            self._retire_source(verified)
            print("Archived", source.name, "saved", row["bytes"] - size, "bytes; exact SHA256 round trip", flush=True)
            return True
        except Exception as exc:
            with self.c.connect() as db:
                state = db.execute("SELECT state FROM archives WHERE url=?", (row["url"],)).fetchone()[0]
            if state != "verified":
                self._state(row["url"], state="pending" if isinstance(exc, InterruptedError) else "failed",
                            error=str(exc)[:2000])
                if part.exists():
                    self._safe(part, [self.c.RAW]).unlink()
            else:
                # A verified archive and its receipt survive any later failure.
                self._state(row["url"], error=str(exc)[:2000])
            print("Archive incomplete", source.name, str(exc)[:200], flush=True)
            return False

    def restore(self, original):
        with self._lock():
            return self._restore(original)

    def _restore(self, original):
        source = self._safe(Path(os.path.abspath(original)), [self.c.RAW])
        with self.c.connect() as db:
            row = db.execute("SELECT * FROM archives WHERE source_path=? AND state IN ('verified','restored')", (str(source),)).fetchone()
            if row is None:
                row = next((r for r in db.execute("SELECT * FROM archives WHERE state IN ('verified','restored')")
                            if Path(r['source_path']).resolve() == source.resolve()), None)
        if row is None:
            raise ValueError("No verified archive for " + str(source))
        row = dict(row)
        archive = self._verify_receipt(row)
        if source.exists():
            if self.c.sha(source) != row["source_sha256"]:
                raise ValueError("Different original already exists")
        else:
            if shutil.disk_usage(self.c.RAW).free < self.free_reserve + row["source_bytes"]:
                raise ValueError("Insufficient free space to restore")
            part = source.with_name(source.name + ".restore.part")
            self._safe(part, [self.c.RAW])
            try:
                with part.open("wb") as out:
                    count, digest = self._stream_member(archive, row["member"], out)
                    out.flush()
                    os.fsync(out.fileno())
                if count != row["source_bytes"] or digest != row["source_sha256"]:
                    raise ValueError("Restored source identity mismatch")
                part.replace(source)
            finally:
                if part.exists():
                    part.unlink()
        with self.c.connect() as db:
            db.execute("UPDATE files SET status='downloaded' WHERE url=?", (row["url"],))
            db.execute("UPDATE archives SET state='restored',error='' WHERE url=?", (row["url"],))
        print("Restored verified original", source, flush=True)
        return source

    def worker(self, downloads_done):
        self.recover()
        processed = 0
        limit = getattr(self.args, "archive_limit", None)
        while not self.c.STOP.is_set():
            row = self.next_archive()
            if row is None:
                if downloads_done.is_set():
                    break
                self.c.STOP.wait(5)
                continue
            try:
                self.archive_one(row)
            except Exception as exc:
                # Unexpected source changes are a hard storage error; never
                # delete the source or call it an archived success.
                print("Storage worker stopped:", repr(exc), flush=True)
                raise
            processed += 1
            if limit is not None and processed >= limit:
                break
        return processed
