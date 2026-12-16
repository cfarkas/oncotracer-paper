"""Encrypt the existing physical inventory locally with EGA's ingestion public key. No network calls."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import fcntl
import hashlib
import io
import json
import os
from pathlib import Path
import re
import shutil
import sys
import tempfile
import time

from inventory import OUT, RAW, ROOT, require, table

sys.path.insert(0, str(OUT / "tools/lib"))
from crypt4gh import header, keys, lib, sodium

# Check the public key against the current EGA Crypt4GH guide before starting a new batch.
# https://ega-archive.org/submission/data/file-preparation/crypt4gh/
FINGERPRINT = "69f33e0bf292bf6b54999624474f94251545ea28c4d9ebfaf85f132ffd7f24cd"
BASE = OUT / "ega_local"
ROLES = {"R1":"sequence", "R2":"sequence", "fastq_pass":"sequence", "fastq_fail":"failed_reads",
         "pod5_pass":"signal", "pod5_fail":"failed_signal", "bam_pass":"instrument_bam"}


def recipient():
    key = keys.get_public_key(str(OUT / "protocol_audit/ingestion.pubkey"))
    require(hashlib.sha256(key).hexdigest() == FINGERPRINT, "Verify the EGA ingestion key")
    return key


def round_trip():
    # Only synthetic data and a temporary test key are ever decrypted here.
    test = os.urandom(2 * lib.SEGMENT_SIZE + 29)
    private = os.urandom(32)
    encrypted, clear = io.BytesIO(), io.BytesIO()
    lib.encrypt([(0, os.urandom(32), sodium.derive_pk(private))], io.BytesIO(test), encrypted)
    encrypted.seek(0)
    lib.decrypt([(0, private, None)], encrypted, clear)
    require(clear.getvalue() == test, "Crypt4GH round-trip failed")


class Input:
    def __init__(self, f):
        self.f = f
        self.sha = hashlib.sha256()
        self.count = 0

    def readinto(self, buffer):
        n = self.f.readinto(buffer)
        self.sha.update(memoryview(buffer)[:n])
        self.count += n
        return n


def encrypted_digests(path, size):
    md5 = hashlib.md5(usedforsecurity=False)
    sha = hashlib.sha256()
    with path.open("rb") as f:
        require(len(list(header.parse(f))) == 1, "Unexpected recipient count")
        segments = (size + lib.SEGMENT_SIZE - 1) // lib.SEGMENT_SIZE
        expected = f.tell() + size + segments * (lib.CIPHER_SEGMENT_SIZE - lib.SEGMENT_SIZE)
        require(expected == path.stat().st_size, "Unexpected encrypted size")
        f.seek(0)
        while block := f.read(4 << 20):
            md5.update(block)
            sha.update(block)
    return dict(encrypted_md5=md5.hexdigest(), encrypted_sha256=sha.hexdigest(), encrypted_bytes=expected)


def protect(pair):
    src, checksum = pair
    path = ROOT / src["original"]
    size, stamp = int(src["bytes"]), int(src["mtime_ns"])
    require(path.resolve().is_relative_to(RAW) and not path.is_symlink(), "Source left the inventory")
    require((path.stat().st_size, path.stat().st_mtime_ns) == (size, stamp), "Source changed")
    role = ROLES[src["kind"]]
    name = src["name"] + ".c4gh"
    target = BASE / role / name
    receipt = BASE / "receipts" / (name + ".json")
    identity = dict(file=name, role=role, bytes=size, source_md5=checksum["md5"],
                    source_sha256=checksum["sha256"], recipient_sha256=FINGERPRINT, state="local_only")
    if receipt.exists():
        record = json.loads(receipt.read_text())
        require(all(record[k] == v for k, v in identity.items()), "Different input or recipient")
        require(target.is_file() and not target.is_symlink() and
                target.stat().st_size == record["encrypted_bytes"] and
                target.stat().st_mtime_ns == record["mtime_ns"], "Check staged file")
        return record
    require(not target.exists(), "Unreceipted ciphertext requires review")
    require(shutil.disk_usage(BASE).free > size + 100 * 1024**3, "Low disk space")
    with tempfile.TemporaryDirectory(dir=BASE / "staging") as tmp:
        temp = Path(tmp) / "file"
        with path.open("rb", buffering=4 << 20) as f, temp.open("xb", buffering=4 << 20) as dest:
            stream = Input(f)
            lib.encrypt([(0, os.urandom(32), recipient())], stream, dest)
            require(stream.count == size and stream.sha.hexdigest() == checksum["sha256"]
                    and os.fstat(f.fileno()).st_mtime_ns == stamp, "Input failed verification")
            dest.flush()
            os.fsync(dest.fileno())
        record = dict(identity, **encrypted_digests(temp, size), mtime_ns=temp.stat().st_mtime_ns)
        info = Path(tmp) / "receipt"
        info.write_text(json.dumps(record, indent=2) + "\n")
        temp.rename(target)
        info.rename(receipt)
    return record


def inventory():
    originals = table(OUT / "originals.tsv")
    receipts = table(OUT / "original_checksums.tsv")
    checked = {r["name"]:r for r in receipts}
    require(len(checked) == len(receipts) == len(originals) == len({r["name"] for r in originals})
            and set(checked) == {r["name"] for r in originals}, "Reconcile original checksums")
    for row in originals:
        name = row["name"]
        require(re.fullmatch(r"L[0-9a-f]{14}_[A-Za-z0-9_]+\.(?:fastq\.gz|pod5|bam)", name)
                and name.startswith(row["library"] + "_" + row["kind"] + "_"), "Unsafe file alias")
        require(all(row[k] == checked[name][k] for k in ("bytes", "mtime_ns")), "Stale receipt")
    order = {role:i for i, role in enumerate(("sequence","failed_reads","signal","failed_signal","instrument_bam"))}
    # Keep each run's acquisition order. The same read in FASTQ, signal and basecaller BAM is one observation.
    return [(r, checked[r["name"]]) for r in sorted(originals,key=lambda x:order[ROLES[x["kind"]]])]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args()
    os.umask(0o077)
    require(not OUT.is_symlink() and not OUT.stat().st_mode & 0o077, "Private workspace required")
    jobs = inventory()
    recipient()
    round_trip()
    print("Crypt4GH test passed.", Counter(ROLES[r["kind"]] for r,c in jobs), flush=True)
    if args.check_only:
        return
    for folder in [BASE, *(BASE / s for s in sorted(set(ROLES.values()) | {"staging", "receipts"}))]:
        folder.mkdir(mode=0o700, exist_ok=True)
        require(not folder.is_symlink() and not folder.stat().st_mode & 0o077, "Unsafe staging folder")
    lock = (BASE / "encryption.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    counts = Counter()
    total = sum(int(r["bytes"]) for r,_ in jobs)
    nbytes = 0
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for i, row in enumerate(pool.map(protect, jobs), 1):
            nbytes += row["bytes"]
            counts[row["role"]] += 1
            info = dict(updated=time.strftime("%Y-%m-%d %H:%M:%S %z"), files=i, total_files=len(jobs),
                        input_bytes=nbytes, total_bytes=total, verified_by_role=counts,
                        complete=i==len(jobs), uploaded_files=0, release="hold")
            if i == 1 or i % 25 == 0 or i == len(jobs):
                print(i, len(jobs), nbytes, flush=True)
            with tempfile.NamedTemporaryFile("w", dir=BASE, delete=False) as tmp:
                json.dump(info, tmp, indent=2)
                tmp.write("\n")
            Path(tmp.name).replace(BASE / "status.json")


if __name__ == "__main__":
    main()
