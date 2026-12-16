"""Preserve acquisition groups when converting a selected multi-run POD5.

Run with tools/pod5_env/bin/python. Source signals are never edited. The original
blue-crab converter rejects mixed acquisitions in a single POD5, so each run is
converted independently and then slow5tools merges distinct read groups.
"""
import argparse
from collections import Counter
from contextlib import ExitStack
import hashlib
import json
from pathlib import Path
import subprocess
import pod5

ROOT = Path(__file__).resolve().parents[1]


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda: f.read(8388608), b""):
            h.update(b)
    return h.hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--pod5", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True, help="New conversion folder")
    p.add_argument("--threads", type=int, default=8)
    args = p.parse_args()
    manifest_path = args.out / "conversion.json"
    fingerprint = sha(args.pod5)
    if manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text())
        if manifest["source_sha256"] == fingerprint and manifest["merged_sha256"] == sha(args.out / "selected.blow5"):
            print("Verified existing acquisition-aware conversion")
            return
        raise ValueError("Conversion inputs/outputs differ; use a new folder")
    args.out.mkdir(parents=True, exist_ok=True)
    if any(args.out.iterdir()):
        raise ValueError("Conversion folder is nonempty without a valid completed manifest")
    counts = Counter()
    writers = {}
    with ExitStack() as stack, pod5.Reader(args.pod5) as source:
        for read in source.reads():
            key = read.run_info.acquisition_id
            if key not in writers:
                path = args.out / ("acquisition_" + key + ".pod5")
                writers[key] = stack.enter_context(pod5.Writer(path))
            writers[key].add_read(read.to_read())
            counts[key] += 1
    commands = []
    with (args.out / "conversion.log").open("w") as log:
        for key in sorted(counts):
            path = args.out / ("acquisition_" + key + ".pod5")
            cmd = [str(ROOT / "tools/pod5_utils/blue-crab"), "p2s", str(path), "-o", str(path.with_suffix(".blow5")), "-p", "1", "-t", str(args.threads)]
            subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, check=True)
            commands.append(cmd)
        merged = args.out / "selected.blow5"
        cmd = [str(ROOT / "tools/slow5tools/slow5tools"), "merge", "-t", str(args.threads), "-o", str(merged), *[str(args.out / ("acquisition_" + key + ".blow5")) for key in sorted(counts)]]
        subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, check=True)
        commands.append(cmd)
        cmd = [str(ROOT / "tools/slow5tools/slow5tools"), "quickcheck", str(merged)]
        subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, check=True)
        commands.append(cmd)
    manifest_path.write_text(json.dumps(dict(status="complete", source=str(args.pod5.resolve()), source_sha256=fingerprint, source_modified=False, acquisition_reads=dict(counts), total_reads=sum(counts.values()), merged=str(merged.resolve()), merged_sha256=sha(merged), commands=commands, pod5_version=pod5.__version__), indent=2) + "\n")
    print("Converted " + str(sum(counts.values())) + " reads across " + str(len(counts)) + " acquisition groups")


if __name__ == "__main__":
    main()
