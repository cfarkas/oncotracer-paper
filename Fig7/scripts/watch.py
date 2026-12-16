"""Summarize the public download queue, restart failed workers and close the archive."""

from collections import Counter, defaultdict
from datetime import datetime
import argparse
import csv
import json
from pathlib import Path
import shutil
import subprocess
import tempfile
import time

from acquire import BASE, RAW, MANIFEST, excluded, excluded_ena, receipt, valid_receipt

WORKERS = {"geo": 3, "ena": 7, "bam": 6, "aux": 2, "signal": 12}
STATUS = BASE / "download_status.tsv"
LOG = BASE / "logs"


def save(dst, rows):
    with tempfile.NamedTemporaryFile("w", dir=dst.parent, delete=False) as f:
        w = csv.DictWriter(f, list(rows[0]), delimiter="\t", lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    Path(f.name).replace(dst)


def snapshot(files):
    now = datetime.now().astimezone().isoformat(timespec="seconds")
    buckets = defaultdict(Counter)
    pending = Counter()
    hashes = []
    exclusions = excluded_ena()
    for a in files:
        c = buckets[a["study"]]
        c["files"] += 1
        n = int(a["bytes"])
        c["total"] += n
        if excluded(a, exclusions):
            c["excluded"] += 1
            continue
        f = RAW / a["path"]
        try:
            if f.is_file():
                c["present"] += min(n, f.stat().st_size)
                meta = json.loads(receipt(a).read_text())
                if valid_receipt(a, f, meta):
                    hashes.append(dict(file=a["path"], bytes=n, sha256=meta["sha256"], url=a["url"]))
                    c["verified"] += 1
                    c["checked"] += n
                    continue
            else:
                part = f.with_suffix(f.suffix + ".part")
                c["present"] += min(n, part.stat().st_size)
        except FileNotFoundError:
            # A worker may have renamed its partial download between checks.
            pass
        pending[list(WORKERS)[int(a["priority"])]] += 1

    def summary(k, c):
        remaining = c["files"] - c["verified"] - c["excluded"]
        if remaining:
            status = "Partial" if c["present"] else "Queued"
        elif c["excluded"]:
            status = "Closed with exclusions" if c["verified"] else "Excluded"
        else:
            status = "Verified"
        return dict(
            study=k,
            status=status,
            verified_files=c["verified"],
            total_files=c["files"],
            excluded_files=c["excluded"],
            pending_files=remaining,
            verified_GB=f'{c["checked"]/1e9:.4f}',
            present_GB=f'{c["present"]/1e9:.4f}',
            total_GB=f'{c["total"]/1e9:.4f}',
            verified_pct=f'{100*c["checked"]/c["total"]:.2f}',
            updated=now,
        )

    total = sum(buckets.values(), Counter())
    summary_rows = [summary(k, v) for k, v in sorted(buckets.items())] + [summary("Total", total)]
    save(STATUS, summary_rows)
    complete = sum(c["verified"] == c["files"] for c in buckets.values())
    print(
        now,
        f'{complete}/{len(buckets)} studies, {total["verified"]}/{len(files)} files,',
        f'{total["checked"]/1e9:.2f} GB verified, {total["present"]/1e9:.2f}/{total["total"]/1e9:.2f} GB present',
        f'{total["excluded"]} excluded,', dict(pending),
        flush=True,
    )
    if not pending:
        assert len(hashes) == len(files) - total["excluded"] == len({h["file"] for h in hashes})
        save(MANIFEST.parent / "verified_files.tsv", hashes)
    return pending


def run(once):
    with MANIFEST.open() as f:
        files = list(csv.DictReader(f, delimiter="\t"))
    if len(files) != 2750 or len({a["study"] for a in files}) != 11:
        raise ValueError("Unexpected archive size. Check the public file list.")
    failures = Counter()
    previous = {}
    retry = {}
    while True:
        pending = snapshot(files)
        if once or not pending or (LOG / "pause_monitor").exists():
            return
        if shutil.disk_usage(RAW).free < 150 * 1024**3:
            print("Less than 150 GiB free, no workers relaunched.", flush=True)
            return
        for name, count in pending.items():
            if count != previous.get(name):
                failures[name] = 0
                previous[name] = count
            if time.time() < retry.get(name, 0):
                continue
            if subprocess.run(
                ["tmux", "has-session", "-t", "=fig7_" + name], stderr=subprocess.DEVNULL
            ).returncode:
                failures[name] += 1
                if failures[name] > 6:
                    if failures[name] == 7:
                        print("Inspect stalled study downloads in", LOG / (name + ".log"), flush=True)
                    continue
                print("Resuming", name, "remaining", count, flush=True)
                subprocess.run(
                    ["bash", str(BASE / "download.sh"), name + ":" + str(WORKERS[name])], check=True
                )
                retry[name] = time.time() + min(3600, 300 * 2 ** (failures[name] - 1))
        if all(failures[k] > 6 for k in pending):
            return
        time.sleep(600)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--once", action="store_true")
    run(parser.parse_args().once)
