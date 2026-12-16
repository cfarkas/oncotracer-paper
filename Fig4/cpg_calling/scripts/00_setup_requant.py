"""Download and verify isolated, pinned ReQuant/f5c/POD5 conversion assets.

This only prepares tools. It does not read or modify patient data.
The SHA256 values pin the upstream artifacts retrieved on 2026-11-17.
"""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import tarfile

ROOT = Path(__file__).resolve().parents[1]
ASSETS = [
    ("requant", "https://codeload.github.com/deRidderLab/requant/tar.gz/974b94d6bb228b19120eaea9e5c6c5b18f3dae37", "raw_data/requant/requant-974b94d.tar.gz", "51c5ecdbc489bbb6388cb38c4d9964af0e2bf9b99cbd4b6273cd931338fe7b9f", "raw_data/requant/source"),
    ("f5c_binary", "https://github.com/hasindu2008/f5c/releases/download/v1.7/f5c-v1.7-binaries.tar.gz", "tools/f5c-v1.7-binaries.tar.gz", "69d7b24cac1957061919d473d6407898261c6196c6109688fbfad02efd22c324", "tools/f5c"),
    ("f5c_source", "https://github.com/hasindu2008/f5c/releases/download/v1.7/f5c-v1.7-release.tar.gz", "tools/f5c-v1.7-release.tar.gz", "043eeb57733a81c6d27b4a4978909d771e496f5c568f6eb43df99200c02e7200", "tools/f5c/source"),
    ("slow5tools", "https://github.com/hasindu2008/slow5tools/releases/download/v1.5.0/slow5tools-v1.5.0-x86_64-linux-binaries.tar.gz", "tools/slow5tools-v1.5.0-x86_64-linux-binaries.tar.gz", "20dadbc0a2209e272b3a03b15b744d717b8966099f18dd50eb80fb8391d58d36", "tools/slow5tools"),
    ("blue_crab", "https://github.com/Psy-Fer/blue-crab/releases/download/v0.6.0/blue-crab-v0.6.0-x86_64-linux-binaries.tar.gz", "tools/blue-crab-v0.6.0-x86_64-linux-binaries.tar.gz", "bdc4b239dfa4d094dd3466ccfd7ec7ed96a524706e7c2240c26e147894b183d5", "tools/pod5_utils"),
]


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def extract(archive, dest):
    dest.mkdir(parents=True, exist_ok=True)
    with tarfile.open(archive) as f:
        for member in f:
            parts = Path(member.name).parts
            if len(parts) < 2:
                continue
            member.name = str(Path(*parts[1:]))
            f.extract(member, path=dest, filter="data")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify-only", action="store_true", help="Verify cached archives and installed tools; do not download or extract.")
    args = parser.parse_args()
    records = []
    for name, url, archive_name, expected, dest_name in ASSETS:
        archive, dest = ROOT / archive_name, ROOT / dest_name
        if not archive.exists():
            if args.verify_only:
                raise FileNotFoundError(archive)
            archive.parent.mkdir(parents=True, exist_ok=True)
            partial = archive.with_suffix(archive.suffix + ".part")
            subprocess.run(["curl", "--fail", "--location", "--retry", "3", "--output", str(partial), url], check=True)
            if sha(partial) != expected:
                raise ValueError("Downloaded checksum mismatch: " + str(partial))
            partial.replace(archive)
        actual = sha(archive)
        if actual != expected:
            raise ValueError("Cached checksum mismatch: " + str(archive))
        if not args.verify_only:
            extract(archive, dest)
        records.append(dict(asset=name, url=url, archive=str(archive.relative_to(ROOT)), sha256=actual, bytes=archive.stat().st_size, installed=str(dest.relative_to(ROOT))))
    versions = {}
    for name, exe in [("f5c_cpu", "tools/f5c/f5c_x86_64_linux"), ("f5c_cuda", "tools/f5c/f5c_x86_64_linux_cuda"), ("slow5tools", "tools/slow5tools/slow5tools"), ("blue_crab", "tools/pod5_utils/blue-crab")]:
        result = subprocess.run([str(ROOT / exe), "--version"], check=True, capture_output=True, text=True)
        versions[name] = dict(executable=exe, sha256=sha(ROOT / exe), output=result.stdout.strip())
    out = ROOT / "tools/requant"
    out.mkdir(parents=True, exist_ok=True)
    (out / "asset_manifest.json").write_text(json.dumps(dict(assets=records, versions=versions, patient_data_used=False), indent=2) + "\n")
    print("Verified five archives and four isolated tools; no patient data read.")


if __name__ == "__main__":
    main()
