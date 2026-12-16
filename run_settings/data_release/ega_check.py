"""Reconcile encrypted file receipts with the study inventory. This never contacts EGA."""
from collections import Counter
import argparse
import json
import os
from pathlib import Path
import re
import tempfile
import time

from inventory import OUT, require, save, table

HERE = OUT / "ega_local"
KINDS = {"R1":"sequence", "R2":"sequence", "fastq_pass":"sequence", "fastq_fail":"failed_reads",
         "pod5_pass":"signal", "pod5_fail":"failed_signal", "bam_pass":"instrument_bam"}


def reconcile():
    items = table(HERE / "metadata/files.tsv")
    originals = {r["name"]+".c4gh":r for r in table(OUT / "original_checksums.tsv")}
    rows = {r["file"]:r for r in items}
    require(len(rows)==len(items) and set(rows)==set(originals), "Incomplete file list")
    total = 0
    ready = Counter()
    receipts = []
    for file in (HERE / "receipts").glob("*.json"):
        r = json.loads(file.read_text())
        key = file.name.removesuffix(".json")
        require(key==r["file"] and key in rows, "Unknown encrypted file")
        row, source = rows[key], originals[key]
        require(row["status"]=="hold" and r["state"]=="local_only" and r["role"]==KINDS[row["role"]],
                "Unexpected release or role")
        require(r["source_sha256"]==source["sha256"] and r["source_md5"]==row["source_md5"]==source["md5"]
                and int(source["bytes"])==r["bytes"]==int(row["bytes"]), "Checksum or size mismatch")
        dest = HERE/r["role"]/key
        require(not dest.is_symlink() and not dest.stat().st_mode & 0o077
                and (dest.stat().st_size,dest.stat().st_mtime_ns)==(r["encrypted_bytes"],r["mtime_ns"]),
                "Encrypted file changed or permissions are too broad")
        require(re.fullmatch("[a-f0-9]{32}",r["encrypted_md5"]) and
                re.fullmatch("[a-f0-9]{64}",r["encrypted_sha256"]), "Encrypted checksum missing")
        receipts.append(dict(file=key, use=row["use"], role=r["role"], source_md5=r["source_md5"],
                             encrypted_md5=r["encrypted_md5"], encrypted_sha256=r["encrypted_sha256"],
                             encrypted_bytes=r["encrypted_bytes"], state="local_only"))
        total += r["bytes"]
        ready[row["use"]] += 1
    if receipts:
        save(HERE/"encrypted_files.tsv",sorted(receipts,key=lambda r:r["file"]))
    complete = len(receipts)==len(rows)
    codefile = OUT / "ega_local_encrypt.exit"
    code = codefile.read_text().strip() if codefile.exists() else ""
    result = dict(updated=time.strftime("%Y-%m-%d %H:%M:%S %z"), checked_files=len(receipts),
                  total_files=len(rows), verified_source_bytes=total,
                  total_source_bytes=sum(int(r["bytes"]) for r in items), checked_by_use=ready,
                  primary_files=sum(r["use"]=="primary" for r in items), encryption_exit=code,
                  local_check_complete=complete and code=="0", network_transfer=False)
    with tempfile.NamedTemporaryFile("w",dir=HERE,delete=False) as temp:
        json.dump(result,temp,indent=2)
        temp.write("\n")
    Path(temp.name).replace(HERE/"verification.json")
    print(json.dumps(result),flush=True)
    if code:
        require(code=="0" and complete, "Review encryption receipts")
    return bool(code)


if __name__=="__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--watch",action="store_true",help="Check the local encryption job until it exits")
    opts = parser.parse_args()
    while not reconcile() and opts.watch:
        time.sleep(120)
