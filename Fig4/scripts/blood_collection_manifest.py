"""Frozen public methylome payload manifests for reproducible retrieval."""
from pathlib import Path
import gzip
import json
import re
import urllib.parse

SCHEMA = "figure4-methylome-download-manifest-v1"


def migrate(db):
    db.execute("""CREATE TABLE IF NOT EXISTS frozen_payloads(
        url TEXT PRIMARY KEY, bytes INTEGER NOT NULL, sha256 TEXT NOT NULL,
        manifest_sha256 TEXT NOT NULL)""")


def freeze(collection, output):
    with collection.connect() as db:
        rows = [dict(r) for r in db.execute("""SELECT * FROM files
            WHERE status IN ('downloaded','archived','reused_existing')
            ORDER BY accession,sample,url""")]
        accessions = sorted({r["accession"] for r in rows})
        studies = [dict(r) for r in db.execute("SELECT accession,title,sample_count,priority FROM series")
                   if r["accession"] in accessions]
    entries = []
    for r in rows:
        if not r["sha256"] or r["bytes"] is None:
            raise ValueError("Completed object has no identity: " + r["url"])
        entries.append(dict(url=r["url"], accession=r["accession"], sample=r["sample"],
                            filename=Path(r["destination"]).name, bytes=r["bytes"],
                            sha256=r["sha256"], title=r["title"], assay=r["assay"],
                            annotations=json.loads(r["annotations"]), priority=r["priority"]))
    document = dict(schema=SCHEMA, frozen_at=collection.now(),
                    purpose="Exact retrieved public objects; not independent donors or admitted training profiles",
                    file_count=len(entries), total_payload_bytes=sum(r["bytes"] for r in entries),
                    series=sorted(studies, key=lambda r:r["accession"]), files=entries,
                    storage_policy="Original payload identity is invariant under verified lossless 7z storage",
                    checksum_basis="Recorded original SHA256; not asserted to be publisher supplied")
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    part = output.with_name(output.name + ".tmp")
    with part.open("wb") as raw:
        with gzip.GzipFile(filename="", mode="wb", fileobj=raw, mtime=0) as archive:
            archive.write(json.dumps(document, separators=(",",":"), ensure_ascii=False).encode())
    part.replace(output)
    summary = dict(manifest=str(output), manifest_sha256=collection.sha(output),
                   schema=SCHEMA, file_count=len(entries), series_count=len(studies),
                   total_payload_bytes=document["total_payload_bytes"], frozen_at=document["frozen_at"])
    collection.write_json(output.with_suffix(".summary.json"), summary)
    return summary


def load(collection, path):
    path = Path(path)
    with gzip.open(path,"rt") as f:
        document = json.load(f)
    if document.get("schema") != SCHEMA:
        raise ValueError("Unrecognized download manifest schema")
    seen, destinations = set(), set()
    accessions = {r["accession"] for r in document["series"]}
    for r in document["files"]:
        if collection.normalize_url(r["url"]) != r["url"]:
            raise ValueError("Manifest URL is not an allowed public GEO supplement")
        if not re.fullmatch(r"GSE[0-9]+",r["accession"]) or r["accession"] not in accessions:
            raise ValueError("Invalid or unlisted series accession")
        if r["filename"] != Path(urllib.parse.urlparse(r["url"]).path).name:
            raise ValueError("Manifest filename does not match URL")
        if r["filename"] in ("", ".", "..") or "/" in r["filename"] or "\\" in r["filename"]:
            raise ValueError("Unsafe manifest filename")
        if type(r["bytes"]) is not int or r["bytes"] < 0 or not re.fullmatch(r"[0-9a-f]{64}",r["sha256"]):
            raise ValueError("Invalid payload identity")
        destination = r["accession"], r["filename"]
        if r["url"] in seen or destination in destinations:
            raise ValueError("Duplicate URL or destination in manifest")
        seen.add(r["url"]);destinations.add(destination)
    if len(seen) != document["file_count"] or sum(r["bytes"] for r in document["files"]) != document["total_payload_bytes"]:
        raise ValueError("Manifest totals disagree with its records")
    document["_sha256"] = collection.sha(path)
    document["_path"] = str(path.resolve())
    return document


def summary(document):
    return dict(manifest=document["_path"], manifest_sha256=document["_sha256"],
                file_count=document["file_count"], series_count=len(document["series"]),
                total_payload_bytes=document["total_payload_bytes"],
                live_search_required=False, expected_identity="Exact original byte count and SHA256")


def install(collection, args, document):
    """Populate a fresh catalog or constrain an existing one to exact URLs."""
    with collection.connect() as db:
        migrate(db)
        for r in document["series"]:
            db.execute("INSERT OR IGNORE INTO series VALUES(?,?,?,?,?,?,?)",
                       (r["accession"],r["title"],r["sample_count"],r["priority"],
                        "screened",document["_path"],"Frozen manifest; no live discovery"))
        for r in document["files"]:
            old = db.execute("SELECT * FROM files WHERE url=?",(r["url"],)).fetchone()
            if old and old["status"] in ("downloaded","archived","reused_existing"):
                if old["bytes"] != r["bytes"] or old["sha256"] != r["sha256"]:
                    raise ValueError("Existing catalog differs from frozen identity: " + r["url"])
            if not old:
                dest = collection.RAW / r["accession"] / r["filename"]
                state = "existing_pending" if dest.is_file() else "queued"
                db.execute("INSERT INTO files VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                           (r["url"],r["accession"],r["sample"],r["title"],
                            json.dumps(r["annotations"]),r["assay"],r["priority"],str(dest),
                            r["bytes"],0,state,None,None,None,None,"",None))
            db.execute("INSERT OR REPLACE INTO frozen_payloads VALUES(?,?,?,?)",
                       (r["url"],r["bytes"],r["sha256"],document["_sha256"]))
        args.allowed_series = sorted(r["accession"] for r in document["series"])
        args.manifest_digest = document["_sha256"]
        db.execute("INSERT OR REPLACE INTO settings VALUES('allowed_series',?)",(json.dumps(args.allowed_series),))
        db.execute("INSERT OR REPLACE INTO settings VALUES('frozen_manifest_sha256',?)",(document["_sha256"],))
        db.execute("INSERT OR REPLACE INTO settings VALUES('frozen_manifest_path',?)",(document["_path"],))
        db.execute("INSERT OR REPLACE INTO settings VALUES('discovery_complete','true')")
    # Adopt previously archived payloads when recreating the database in place.
    # Archive bytes are hashed; the receipt binds them to the original identity.
    for r in document["files"]:
        with collection.connect() as db:
            row = db.execute("SELECT * FROM files WHERE url=?",(r["url"],)).fetchone()
        if row["status"] != "queued":
            continue
        dest = Path(row["destination"])
        archive = dest.with_name(dest.name+".7z")
        receipt_path = archive.with_name(archive.name+".json")
        if not archive.exists() and not receipt_path.exists():
            continue
        if not archive.is_file() or not receipt_path.is_file():
            raise ValueError("Incomplete existing archive/receipt: " + str(archive))
        receipt = json.loads(receipt_path.read_text())
        if (receipt["original"]["sha256"] != r["sha256"]
            or receipt["original"]["bytes"] != r["bytes"]
            or receipt["archive"]["member"] != dest.name
            or archive.stat().st_size != receipt["archive"]["bytes"]
            or collection.sha(archive) != receipt["archive"]["sha256"]):
            raise ValueError("Existing archive differs from frozen payload: " + str(archive))
        with collection.connect() as db:
            db.execute("INSERT OR REPLACE INTO archives VALUES(?,?,?,?,?,?,?,?,?,?,?,?)",
                       (r["url"],str(dest),r["bytes"],r["sha256"],str(archive),
                        archive.stat().st_size,receipt["archive"]["sha256"],dest.name,
                        "verified","",str(receipt_path),receipt["verified_at"]))
            db.execute("UPDATE files SET status='archived',bytes=?,sha256=?,reserved_bytes=?,completed_at=? WHERE url=?",
                       (r["bytes"],r["sha256"],r["bytes"],collection.now(),r["url"]))
    policy = collection.BASE/"collection_policy.json"
    data = json.loads(policy.read_text())
    data.update(frozen_manifest=summary(document), allowed_series=args.allowed_series,
                collection_mode="frozen URLs; no live search or companion exclusion",
                excluded="Only records outside the frozen manifest; original companion objects retained")
    collection.write_json(policy,data)
    return summary(document)


def expected(collection, url):
    with collection.connect() as db:
        row=db.execute("SELECT bytes,sha256 FROM frozen_payloads WHERE url=?",(url,)).fetchone()
    return dict(row) if row else None


def check(identity, size, digest):
    if identity and (size != identity["bytes"] or digest != identity["sha256"]):
        raise ValueError("Payload differs from frozen byte count/SHA256; new content not accepted")


def result(collection, manifest_digest):
    with collection.connect() as db:
        rows = db.execute("""SELECT f.status,COUNT(*) n FROM files f JOIN frozen_payloads p ON f.url=p.url
            WHERE p.manifest_sha256=? GROUP BY f.status""",(manifest_digest,)).fetchall()
    states = {r["status"]:r["n"] for r in rows}
    pending = {s:n for s,n in states.items() if s not in ("downloaded","archived","reused_existing")}
    data = dict(status="complete" if not pending else "incomplete",
                manifest_sha256=manifest_digest,files_by_status=states,unresolved_files=sum(pending.values()),
                checked_at=collection.now())
    collection.write_json(collection.BASE/"reproduction_status.json",data)
    return data
