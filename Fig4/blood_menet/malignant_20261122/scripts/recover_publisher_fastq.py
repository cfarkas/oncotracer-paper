"""Recover a missing ENA mate from its lossless NCBI archive and verify publisher identity."""
import fcntl
import gzip
import hashlib
import json
import sqlite3
import shutil
import xml.etree.ElementTree as ET
import subprocess
import sys
import time
import zlib
from pathlib import Path
from malignant_common import BASE, FIG4, now, write_json

ACC = "SRR37225476"
ARCHIVE_MD5 = "0b5fba217f6f84561a2153a3ac9fc0d1"
ARCHIVE_BYTES = 21135575497
ARCHIVE_URL = "https://sra-pub-run-odp.s3.amazonaws.com/sra/"+ACC+"/"+ACC
WORK = BASE/"recovery"/ACC


def digest(path, alg):
    with path.open("rb") as f:
        return hashlib.file_digest(f, alg).hexdigest()


def toolkit(name):
    return shutil.which(name) or str(Path(sys.base_prefix)/'bin'/name)


def main():
    manifest = json.loads((BASE/"download_manifest.json").read_text())
    entry, = [r for r in manifest["files"] if r["url"].endswith("/"+ACC+"_1.fastq.gz")]
    archive = WORK/(ACC+".sra")
    candidate = WORK/Path(entry["relative_path"]).name
    receipt = WORK/"publisher_fastq.json"
    if not receipt.exists():
        while not archive.exists() or Path(str(archive)+".aria2").exists() or archive.stat().st_size!=ARCHIVE_BYTES:
            time.sleep(30)
        st=archive.stat()
        identity=dict(path=str(archive.resolve()),bytes=st.st_size,mtime_ns=st.st_mtime_ns,ctime_ns=st.st_ctime_ns,md5=ARCHIVE_MD5,url=ARCHIVE_URL)
        verified=WORK/"source_md5.json"
        if not verified.exists() or json.loads(verified.read_text())!=identity:
            if digest(archive,"md5") != ARCHIVE_MD5:
                raise ValueError("NCBI archive checksum mismatch")
            write_json(verified,identity)
        with sqlite3.connect("file:"+str(BASE/"collection.sqlite")+"?mode=ro",uri=True) as db:
            dest, status = db.execute("SELECT destination,status FROM files WHERE url=?", (entry["url"],)).fetchone()
        if status in {"archived","downloaded","reused_original"}:
            return
        # Confirm conversion against a directly obtained ENA prefix before expanding the whole accession.
        prefix = Path(dest+".part")
        cmd = [toolkit("fastq-dump"),"-X","10000","--split-spot","--skip-technical","--stdout",
               "--defline-seq","@"+ACC+".$si $si/$ri","--defline-qual","+",str(archive)]
        preview = subprocess.check_output(cmd).splitlines(keepends=True)
        mate1 = b"".join(line for i,line in enumerate(preview) if i%8 < 4)
        if len(preview)!=80000 or not mate1.startswith(("@"+ACC+".1 1/1\n").encode()):
            raise ValueError("Unexpected SRA spot layout")
        if prefix.exists():
            with gzip.open(prefix,"rb") as f:
                if f.read(len(mate1))!=mate1:
                    raise ValueError("Reconstructed sequence/quality records differ from the ENA prefix")
            mate2=b"".join(line for i,line in enumerate(preview) if i%8 >= 4)
            second=next(v["url"] for v in manifest["files"] if v["url"].endswith("/"+ACC+"_2.fastq.gz"))
            with sqlite3.connect("file:"+str(BASE/"collection.sqlite")+"?mode=ro",uri=True) as db:
                mate2_path,mate2_status=db.execute("select destination,status from files where url=?",(second,)).fetchone()
            if mate2_status in {"downloaded","reused_original"}:
                with gzip.open(mate2_path,"rb") as f:
                    if f.read(len(mate2))!=mate2:raise ValueError("Mate 2 differs from the ENA file")
                counts=ET.fromstring(subprocess.check_output([toolkit("sra-stat"),"--quick","--xml",str(archive)]))
                ena=entry["annotations"]["ENA"]
                if (ena["run_accession"]!=ACC or ena["library_layout"]!="PAIRED" or
                    int(counts.get("spot_count"))!=int(ena["read_count"]) or int(counts.get("base_count_bio"))!=int(ena["base_count"])):
                    raise ValueError("NCBI and ENA run inventories differ")
                write_json(WORK/"source_archive.json",dict(archive=identity,accession=ACC,source="NCBI SRA",
                    paired_spots=int(ena["read_count"]),biological_bases=int(ena["base_count"]),
                    records_compared_per_mate=10000,matched_mates=[entry["url"],second],verified_at=now()))
        extracted = WORK/"extracted"
        extracted.mkdir(exist_ok=True)
        first=extracted/(ACC+"_1.fastq")
        if not (extracted/"completed.json").exists():
            args=[toolkit("fasterq-dump"),"--split-files","--skip-technical","--force","--threads","12",
                  "--seq-defline","@"+ACC+".$si $si/$ri","--qual-defline","+",
                  "-o",str(extracted/(ACC+".fastq")),"-t",str(extracted/"scratch"),str(archive)]
            subprocess.run(args,check=True,cwd=extracted)
            with first.open("rb") as f:
                if f.read(len(mate1))!=mate1:raise ValueError("Full conversion differs from the pilot")
            write_json(extracted/"completed.json",{"command":args,"mate1_bytes":first.stat().st_size})
        partial=candidate.with_suffix(".building.gz")
        compress=zlib.compressobj(6,zlib.DEFLATED,31,8)
        with first.open("rb") as f, partial.open("wb") as output:
            for block in iter(lambda: f.read(8*1024*1024),b""):
                output.write(compress.compress(block))
            output.write(compress.flush())
        if partial.stat().st_size!=entry["expected_bytes"] or digest(partial,"md5")!=entry["publisher_md5"]:
            raise ValueError("Converted payload differs from ENA byte count or publisher MD5. Direct transfer continues.")
        partial.replace(candidate)
        write_json(receipt,dict(path=str(candidate),url=entry["url"],bytes=candidate.stat().st_size,
            md5=entry["publisher_md5"],sha256=digest(candidate,"sha256"),verified_at=now(),
            sra_url=ARCHIVE_URL,sra_bytes=ARCHIVE_BYTES,sra_md5=ARCHIVE_MD5,reference_prefix_records=10000))
    if receipt.is_file() and candidate.is_file():
        # These two uncompressed temporary exports can be recovered from the verified archive.
        for n in (1, 2):
            (WORK/"extracted"/(ACC+f"_{n}.fastq")).unlink(missing_ok=True)
    # Ask the existing collector to reopen its single outstanding transfer. Its ordinary
    # verifier independently checks size, both digests, and gzip before publishing the row.
    sys.path.insert(0,str(FIG4/"scripts"))
    from methylome_download_manager import stop_worker
    with sqlite3.connect("file:"+str(BASE/"collection.sqlite")+"?mode=ro",uri=True) as db:
        status=db.execute("SELECT status FROM files WHERE url=?", (entry["url"],)).fetchone()[0]
    if status not in {"downloaded","archived","reused_original"}:
        if not stop_worker("malignant",timeout=180):raise RuntimeError("Collector is still draining")
        subprocess.run(["bash",str(FIG4/"01_gather_all_methylome_data.sh"),"resume"],check=True)


if __name__=="__main__":
    with (WORK/".conversion.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        main()
