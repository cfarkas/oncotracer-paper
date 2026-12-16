"""Read the November intake and route its coded libraries to the pooled OncoTracer project."""
import csv
import hashlib
import json
from pathlib import Path

PROJECT = "ONT_Nov2026"


def release_image():
    record = json.loads(Path(__file__).with_name("native_release.json").read_text())
    return record["image"]


def folder(paper):
    return Path(paper)/"run_settings/ont_nov2026_pool/state"


def registered(paper):
    path = folder(paper)/"specimens.tsv"
    if not path.is_file():
        return {}
    with path.open() as f:
        rows = list(csv.DictReader(f,delimiter="\t"))
    result = {r["sample"]: r for r in rows}
    if len(rows)!=len(result) or len({r["barcode"] for r in rows})!=len(rows):
        raise ValueError("Duplicate specimen or barcode in November registry")
    return result


def completed(paper):
    record = folder(paper)/"oncotracer_completed.json"
    if not record.is_file():
        return {}
    receipt=json.loads(record.read_text())
    path=Path(receipt["assessment"]["path"])
    expected=(Path(paper)/"oncotracer_outputs"/PROJECT/"results/06_workflow_summary/cna_assessment.tsv").resolve()
    if path.resolve()!=expected or hashlib.sha256(path.read_bytes()).hexdigest()!=receipt["assessment"]["sha256"]:
        raise ValueError("November OncoTracer assessment does not match its receipt")
    rows = registered(paper)
    verify_native_tables(path,rows)
    return rows


def verify_native_tables(path, rows):
    with path.open() as f:
        assessed=[r["sample"] for r in csv.DictReader(f,delimiter="\t")]
    if len(assessed)!=len(rows) or set(assessed)!=set(rows):
        raise ValueError("Expected one OncoTracer assessment per November specimen")
    results=path.parents[1]
    variants=json.loads((results/"08_variants/variant_status.json").read_text())
    variant_ids=[r["sample"] for r in variants["samples"]]
    if (variants.get("overall_status")!="complete" or variants.get("failed_samples")
            or len(variant_ids)!=len(rows) or set(variant_ids)!=set(rows)):
        raise ValueError("The native variant results are incomplete for the November intake")
    methylation=json.loads((results/"07_methylation/methylation_status.json").read_text())
    measured=methylation["samples"]
    if len(measured)!=len(rows) or {r["sample"] for r in measured}!=set(rows):
        raise ValueError("Expected one native methylation result per November specimen")
    for sample in measured:
        sid=sample["sample"]
        model="sturgeon" if rows[sid]["domain"]=="CNS" else "marlin"
        if (sample.get("classifier")!=model or sample.get("status") not in
                {"complete","no_cpg_modifications","no_classifier_probes"}):
            raise ValueError("A native methylation result is incomplete or misrouted: "+sid)


def coverage_view(paper):
    """Give the historical depth scanner its existing layout with per-project BAM links."""
    base=Path(paper)/"oncotracer_outputs"
    view=folder(paper)/"paper_input_view/results"
    bam_folder=view/"01_samurai_ont/bam"
    bam_folder.mkdir(parents=True,exist_ok=True)
    def link(source, target):
        if target.is_symlink() and target.resolve()==source.resolve():
            return
        try:
            target.symlink_to(source.resolve(),target_is_directory=source.is_dir())
        except FileExistsError:
            if target.resolve()!=source.resolve():raise ValueError("Input view collision: "+str(target))
    for entry in (base/"ONT_Fresh/results").iterdir():
        if entry.name!="01_samurai_ont":link(entry,view/entry.name)
    for project in ("ONT_Fresh",PROJECT):
        raw=base/project/"results/01_samurai_ont/bam"
        for item in raw.glob("*.sorted.bam*"):
            link(item,bam_folder/item.name)
    return view
