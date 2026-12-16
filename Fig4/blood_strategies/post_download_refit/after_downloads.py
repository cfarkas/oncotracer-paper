"""Start the reference refit after all six collections verify, then publish the three figures."""
import argparse
import fcntl
import json
import os
import sqlite3
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
FIG = HERE.parents[1]
PAPER = FIG.parent
RUN = HERE / "run_20261204"
EXPECTED = {"blood", "malignant", "normal_blood", "brain", "additional", "erythroid"}


def write_status(stage, **details):
    target = HERE / "status.json"
    temporary = target.with_suffix(".tmp")
    temporary.write_text(json.dumps(dict(stage=stage, checked_at=datetime.now(timezone.utc).isoformat(),
                                         pid=os.getpid(), **details), indent=2)+"\n")
    temporary.replace(target)


def available_source_archive():
    """Identify a complete primary archive for the one ENA FASTQ still in transfer."""
    collection = FIG/"blood_menet/malignant_20261122"
    receipt = collection/"recovery/SRR37225476/source_archive.json"
    if not receipt.is_file():
        return None
    proof = json.loads(receipt.read_text())
    archive = receipt.parent/"SRR37225476.sra"
    identity = proof["archive"]
    stat = archive.stat()
    if (Path(identity["path"]) != archive or identity["bytes"] != stat.st_size
            or (identity["mtime_ns"], identity["ctime_ns"]) != (stat.st_mtime_ns, stat.st_ctime_ns)
            or identity["md5"] != "0b5fba217f6f84561a2153a3ac9fc0d1"
            or proof["accession"] != "SRR37225476" or proof["records_compared_per_mate"] != 10000):
        raise ValueError("The primary SRA validation is stale")
    with sqlite3.connect("file:"+str(collection/"collection.sqlite")+"?mode=ro",uri=True) as db:
        pending = {r[0] for r in db.execute(
            "SELECT url FROM files WHERE status NOT IN ('downloaded','archived','reused_original')")}
    if pending != {proof["matched_mates"][0]}:
        return None
    return dict(receipt=str(receipt), accession=proof["accession"], paired_spots=proof["paired_spots"],
                biological_bases=proof["biological_bases"], pending_fastq_url=proof["matched_mates"][0],
                role="Bulk AML sequencing, no measured cell fractions")


def check_downloads():
    output = subprocess.check_output(["bash", str(FIG/"01_gather_all_methylome_data.sh"), "status"], cwd=PAPER)
    report = json.loads(output)
    rows = {r["collection"]:r for r in report["collections"]}
    if set(rows) != EXPECTED:
        raise ValueError("The download status did not cover all six collections.")
    pending = {k:{"status":r["status"],"verified_files":r["verified_files"],
                  "partial_bytes":r.get("unverified_partial_bytes",0)}
               for k,r in rows.items() if r["status"]!="complete" or r.get("unverified_partial_bytes",0)}
    if set(pending)=={"malignant"} and (alternate:=available_source_archive()):
        report["equivalent_primary_sequencing_source"]=alternate
        pending={}
    return report, pending


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    if args.check:
        report, pending = check_downloads()
        print(json.dumps(dict(checked_at=report["checked_at"], pending=pending,
                              completed_primary_alternative=report.get("equivalent_primary_sequencing_source")), indent=2))
        return
    with (HERE/".worker.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if (RUN/"publication_complete.json").exists():
            return
        while True:
            report,pending = check_downloads()
            if not pending:
                break
            write_status("waiting_for_downloads", pending=pending)
            time.sleep(45)
        RUN.mkdir(exist_ok=True)
        (RUN/"verified_collections.json").write_text(json.dumps(report,indent=2)+"\n")
        tool_path=os.pathsep.join(dict.fromkeys([str(Path(sys.executable).parent),str(Path(sys.base_prefix)/"bin"),*os.get_exec_path()]))
        env = dict(os.environ, PATH=tool_path, PYTHONDONTWRITEBYTECODE="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1",
                   OMP_NUM_THREADS="4", MPLBACKEND="Agg", PYTHONUNBUFFERED="1")
        stage = "preparing_references"
        try:
            for stage, command in [
                ("preparing_references", [sys.executable, str(HERE/"prepare_references.py"), str(RUN)]),
                ("refitting_blood_models", [sys.executable, str(HERE/"fit.py"), str(RUN)]),
                ("updating_figures", [sys.executable, str(HERE/"publish.py"), str(RUN)]),
            ]:
                write_status(stage)
                with (RUN/(stage+".log")).open("a") as stream:
                    subprocess.run(command, cwd=PAPER, env=env, stdout=stream, stderr=subprocess.STDOUT, check=True)
            write_status("complete", receipt=str(RUN/"publication_complete.json"))
        except Exception as exc:
            write_status("failed", step=stage, error=str(exc))
            raise


if __name__ == "__main__":
    main()
