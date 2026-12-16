"""Check the source snapshot or materialize a private copy outside the repository."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import tempfile

HERE = Path(__file__).resolve().parent
TOKEN = re.compile(r"Local(?:Study|Identity|Contact|Disk|Run|Local)[a-f0-9]{16}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bindings", type=Path, help="Restricted binding file held by the data custodian")
    parser.add_argument("--dest", type=Path, help="A new directory outside this checkout")
    args = parser.parse_args()
    if bool(args.dest) != bool(args.bindings):
        parser.error("Specify both --dest and --bindings for a protected build")
    os.umask(0o077)
    with (HERE/"sources.tsv").open() as f:
        rows=list(csv.DictReader(f, delimiter="\t"))
    paths={r["file"] for r in rows}
    if not rows or len(paths)!=len(rows):
        raise ValueError("The source index contains missing or repeated entries")
    if args.dest:
        dest=args.dest.resolve()
        if dest.is_relative_to(HERE) or dest.exists() or args.bindings.resolve().is_relative_to(HERE):
            parser.error("Keep private paths outside the repository and select a new destination")
        private=json.loads(args.bindings.read_text())
        if paths!=set(private["originals"]):
            raise ValueError("Private settings and code versions differ")
    staged={}
    for row in rows:
        key = row["file"]
        src = HERE/key
        if src.resolve()!=src or not src.is_relative_to(HERE) or not src.is_file():
            raise ValueError("Invalid script path")
        code=src.read_bytes()
        if hashlib.sha256(code).hexdigest()!=row["sha256"]:
            raise ValueError(f"Changed source {key}")
        if args.dest:
            code=TOKEN.sub(lambda m: private["bindings"][m[0]],code.decode()).encode()
            if hashlib.sha256(code).hexdigest()!=private["originals"][key]:
                raise ValueError(f"Failed restoration {key}")
        if src.suffix==".py":
            compile(code,key,"exec")
        elif src.suffix in {".sh",".bash"}:
            subprocess.run(["bash","-n"],input=code,check=True)
        staged[key]=code
    if args.dest:
        with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
            for key,code in staged.items():
                target=Path(tmp)/key
                target.parent.mkdir(parents=True,exist_ok=True)
                target.write_bytes(code)
                target.chmod(0o700 if os.access(HERE/key,os.X_OK) else 0o600)
            (Path(tmp)/"scripts").symlink_to("Fig1/scripts",target_is_directory=True)
            Path(tmp).rename(dest)
    print(f"Verified {len(rows)} source hashes, Python syntax and shell syntax.")
    if args.dest:
        print("Verified original source hashes in the private build.")


if __name__=="__main__":
    main()
