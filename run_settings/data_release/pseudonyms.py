"""Prepare coded copies locally. Read sequences remain sensitive after header replacement."""
import fcntl
import gzip
import hashlib
import json
import os
from pathlib import Path
import re
import secrets
import subprocess
import tempfile

from inventory import OUT, RAW, ROOT, require, save, table

PRIVATE = OUT / "restricted_fastq"
KEY = OUT / "derivative_key.tsv"


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def aliases():
    """Use separate random codes for the processed archive and restricted FASTQ review."""
    review = table(OUT / "ncbi_review.tsv")
    expected = {r["library"] for r in review}
    require(len(expected) == len(review) and all(r["release"] == "hold" for r in review),
            "Review the candidate list")
    if not KEY.exists():
        save(KEY, [dict(library=k, track="X" + secrets.token_hex(12),
                        private_sample="P" + secrets.token_hex(12),
                        private_group="G" + secrets.token_hex(12)) for k in sorted(expected)])
    require(not KEY.is_symlink() and not KEY.stat().st_mode & 0o077, "Protect the lookup table")
    rows = table(KEY)
    require(len(rows) == len(expected) and {r["library"] for r in rows} == expected,
            "Different library list in the private key")
    for col, prefix in [("track","X"), ("private_sample","P"), ("private_group","G")]:
        codes = {r[col] for r in rows}
        require(len(codes) == len(expected) and all(re.fullmatch(prefix + "[0-9a-f]{24}", k) for k in codes),
                "Invalid or repeated alias")
    return {r["library"]: r for r in rows}


def recode(src, dst, sample, group, verify=False):
    """Only the bases and quality strings survive. Rebuild both FASTQ annotation lines."""
    require(re.fullmatch("P[0-9a-f]{24}", sample) and re.fullmatch("G[0-9a-f]{24}", group),
            "Unsafe alias")
    tail = f" sample_id={sample} protocol_group_id={group}\n".encode("ascii")
    payload = hashlib.sha256()
    n = bases = 0
    while header := src.readline():
        seq, plus, qual = src.readline(), src.readline(), src.readline()
        require(header.startswith(b"@") and plus.startswith(b"+") and seq.endswith(b"\n")
                and qual.endswith(b"\n") and len(seq) == len(qual) and len(seq) > 1,
                "Malformed or truncated FASTQ")
        n += 1
        bases += len(seq) - 1
        name = b"@" + sample.encode("ascii") + b"." + str(n).encode("ascii") + tail
        if verify:
            require(header == name and plus == b"+\n", "Unexpected annotation in coded FASTQ")
        else:
            dst.writelines((name, seq, b"+\n", qual))
        payload.update(seq)
        payload.update(qual)
    require(n > 0, "Empty FASTQ")
    return dict(reads=n, bases=bases, payload_sha256=payload.hexdigest())


def make_copy(original, expected_hash, sample, group, folder):
    require(digest(original) == expected_hash, "Original differs from inventory")
    dest = folder / (sample + ".fastq.gz")
    with dest.open("xb") as f, gzip.open(original, "rb") as src:
        # Suppress gzip timestamps and the original file name. The compressor only receives coded records.
        with subprocess.Popen(["pigz", "-n", "-p", "6", "-2", "-c"], stdin=subprocess.PIPE,
                              stdout=f) as writer:
            with writer.stdin as pipe:
                expected = recode(src, pipe, sample, group)
            require(writer.wait() == 0, "Compression failed")
    with gzip.open(dest, "rb") as check:
        require(recode(check, None, sample, group, verify=True) == expected,
                "Sequence or quality changed")
    with dest.open("rb") as f:
        require(f.read(8) == b"\x1f\x8b\x08\0\0\0\0\0", "Unexpected gzip metadata")
    require(digest(original) == expected_hash, "Original changed during verification")
    return dict(**expected, sha256=digest(dest), original_sha256=expected_hash,
                headers_verified=True, original_unchanged=True, release="restricted")


def main():
    os.umask(0o077)
    require(not OUT.is_symlink() and not OUT.stat().st_mode & 0o077, "Protect the archive folder")
    with (OUT / "codes.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        key = aliases()
    originals = {r["name"]: r for r in table(OUT / "originals.tsv")}
    files = {r["name"]: r for r in table(OUT / "ega_candidates.tsv")}
    flags = table(OUT / "header_flags.tsv")
    require(flags and not PRIVATE.exists(), "No flags or a protected copy already exists")
    with tempfile.TemporaryDirectory(dir=OUT) as temp:
        stage = Path(temp)
        report = []
        for flag in flags:
            name = flag["name"]
            item, source = files[name], originals[name]
            require(item["platform"] == "ONT" and item["kind"] == "fastq_pass"
                    and item["library"] == source["library"] and item["release"] == "hold",
                    "Review read layout before rewriting")
            code = key[item["library"]]
            src = ROOT / source["original"]
            require(not src.is_symlink() and src.resolve().is_relative_to(RAW), "Check input")
            report.append(make_copy(src, item["sha256"], code["private_sample"], code["private_group"], stage))
        (stage / "verification.json").write_text(json.dumps(report, indent=2) + "\n")
        stage.rename(PRIVATE)
    print("Verified", len(report), "restricted copies,", sum(r["reads"] for r in report), "records")


if __name__ == "__main__":
    main()
