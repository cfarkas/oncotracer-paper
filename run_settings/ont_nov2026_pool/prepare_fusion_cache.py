"""Reuse fully verified historical read evidence when the BAM extractor is identical.

Run alongside the main Supplementary Figure 1 process. Each worker publishes a
separate per-library cache atomically. The normal exporter rechecks these caches
and applies the current cohort-wide classification and controls.
"""
import ast
import concurrent.futures
import hashlib
import json
import os
from pathlib import Path
import sqlite3
import sys
import uuid

PAPER = Path(__file__).resolve().parents[2]
SUPP = PAPER / "Supp1"
sys.path.insert(0, str(SUPP))
import fusion_analysis as fusion

OLD = SUPP / "archive/native_history/versions/fusion_analysis_v0_2_0.py"
CURRENT = SUPP / "fusion_analysis.py"
CACHE = SUPP / "results/.cache"
STATE = Path(__file__).resolve().parent / "state"
REPORT = STATE / "supp1_cache_provenance.json"

def extraction_ast(source):
    # Only inventory, CLI and cohort reporting lie outside the per-BAM extraction.
    excluded = {"sample_metadata", "discover", "export_results", "parser", "main",
                "read_exclusions", "reclassify_verified_export"}
    result = {}
    for node in ast.parse(source.read_text()).body:
        if isinstance(node, (ast.FunctionDef, ast.ClassDef)) and node.name not in excluded:
            result[node.name] = ast.dump(node)
        if isinstance(node, (ast.Assign, ast.AnnAssign)):
            target = ast.unparse(node.targets[0] if isinstance(node, ast.Assign) else node.target)
            if target != "VERSION":
                result[target] = ast.dump(node)
    return result

def cache_key(fingerprint):
    return hashlib.sha256(json.dumps(fingerprint, sort_keys=True).encode()).hexdigest()

def compatible_key(fingerprint):
    return cache_key({k:v for k,v in fingerprint.items() if k not in ("version", "script_sha256")})

def from_readonly(path):
    return sqlite3.connect(path.resolve().as_uri()+"?mode=ro", uri=True)

def historical_caches(old_sha):
    found = {}
    for path in CACHE.glob("*.sqlite"):
        if ".partial-" in path.name: continue
        with from_readonly(path) as db:
            meta = {k:json.loads(v) for k,v in db.execute("SELECT key,value FROM metadata")}
        fp = meta["fingerprint"]
        if meta.get("complete") is True and fp["script_sha256"] == old_sha and fp["version"] == "0.2.0":
            if cache_key(fp) != path.stem:
                raise ValueError(f"Incorrect historical fingerprint for {path}")
            found[compatible_key(fp)]=path
    return found

def main():
    legacy, current = fusion.digest(OLD), fusion.digest(CURRENT)
    if legacy != "87db757ce3b93d75f64b6fd04a28ea7117ea40bec32121c44a04b9b7be0cec3a" or extraction_ast(OLD)!=extraction_ast(CURRENT):
        raise ValueError("The extraction implementations differ")
    args = fusion.parser().parse_args(["--paper",str(PAPER),"--outdir",str(CACHE.parent),"--threads","2","--no-progress"])
    annotation=args.annotation.resolve()
    genes=fusion.Genes.load(annotation,args.annotation_format)
    annotation_sha=fusion.digest(annotation)
    historical=historical_caches(legacy)
    inventory=fusion.discover(PAPER,None,False,None,None)
    for row in inventory:
        row.update(fusion.readiness(row,args.stable_seconds))
        if row["status"] != "ready": raise ValueError(row["library_id"]+" "+str(row["status"]))
    def work(row):
        fp=fusion.cache_fingerprint(row,args,annotation_sha,current)
        dest=CACHE/(cache_key(fp)+".sqlite")
        previous=historical.get(compatible_key(fp))
        kind="verified current scan"
        if not dest.exists() and previous is not None:
            tmp=dest.with_name(dest.stem+".partial-"+uuid.uuid4().hex+".sqlite")
            try:
                with from_readonly(previous) as source, sqlite3.connect(tmp) as db:
                    if source.execute("PRAGMA quick_check").fetchone()!=("ok",):raise ValueError(str(previous))
                    source.backup(db)
                    # Keep historical extraction identity in addition to the acceptance fingerprint.
                    db.execute("UPDATE metadata SET value=? WHERE key='fingerprint'",(json.dumps(fp),))
                    db.execute("INSERT OR REPLACE INTO metadata VALUES (?,?)",("verified_historical_extraction",json.dumps(dict(original=str(previous),original_script_sha256=legacy,verified_code=sorted(extraction_ast(OLD))))))
                if fp!=fusion.cache_fingerprint(row,args,annotation_sha,current): raise ValueError("Input changed")
                os.replace(tmp,dest)
            finally:
                if tmp.exists():tmp.unlink()
            kind="verified identical historical extraction"
        elif not dest.exists():
            kind="new full BAM scan"
        path,counts,_=fusion.scan_sample(row,genes,args,CACHE,annotation_sha,current)
        print(row["library_id"],kind,counts.get("alignment_records"),flush=True)
        return dict(library=row["library_id"],operation=kind,database=path.name,previous=previous.name if previous else None,
                    alignments=counts.get("alignment_records",0))
    # Process the new ONT libraries immediately and progress across distinct BAMs.
    rows=sorted(inventory,key=lambda r:(r["collection"]!="ONT",r["library_id"]),reverse=False)
    completed=[]
    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as pool:
        pending=[pool.submit(work,row) for row in rows]
        for job in concurrent.futures.as_completed(pending):
            completed.append(job.result())
    fusion.write_json(REPORT,dict(verified_functions_and_constants=sorted(extraction_ast(OLD)),old_script=legacy,
                      current_script=current,annotation=annotation_sha,libraries=sorted(completed,key=lambda row:row["library"])))
if __name__=="__main__":
    main()

