"""Prepare a coded local worksheet for the EGA Submitter Portal. No transfer or sign-off."""
import csv
from collections import Counter, defaultdict
from datetime import date, datetime
import json
import mmap
import os
from pathlib import Path
import re
import secrets
import tempfile

import jsonschema
import openpyxl
import pyarrow as pa
import yaml

from inventory import OUT, ROOT, require, table, save

DEST = OUT / "ega_local/metadata"
SPEC = OUT / "protocol_audit/ega-spec.yaml"
BOOK = ROOT.parent / "patient_database_2026/Base_datos_trazabilidad_oncotracer_ai_unificada.xlsx"
TITLE = "Low-pass whole-genome sequencing and native cytosine modification profiling in a cross-platform cancer cohort"
STUDY = {
    "title": TITLE,
    "study_type": "Whole Genome Sequencing",
    "description": ("Low-pass whole-genome sequencing of blood, bone marrow and tissue with Oxford Nanopore "
                    "and Illumina instruments. A subset of specimens was measured on both platforms. "
                    "The study evaluates copy-number changes, sequence variation and cell-type composition "
                    "from native DNA methylation. Controlled access is required.")
}


def registry():
    """Link by exact specimen codes. Consent flags are evidence for review, never an export instruction."""
    with (ROOT / "metadata/patient_metadata.csv").open(encoding="utf-8-sig") as f:
        index = {}
        for row in csv.DictReader(f):
            for alias in json.loads(row["source_specimen_ids_json"] or "[]"):
                require(alias not in index, "Nonunique specimen link")
                index[alias] = row
    wb = openpyxl.load_workbook(BOOK, read_only=True, data_only=True)
    records = wb["oncotracer_ai"].iter_rows(values_only=True)
    fields = next(records)
    required = ["codigo_muestra", "RUT", "consentimiento_informado",
                "fecha_consentimiento_informado", "sexo"]
    columns = {k: fields.index(k) for k in required}
    current = {}
    for row in records:
        key = str(row[columns["codigo_muestra"]] or "").strip().upper()
        if key:
            require(key not in current, "Duplicate current specimen")
            current[key] = {k:row[i] for k,i in columns.items()}
    wb.close()
    return index, current


def valid_identifier(value):
    # Only accept full local identifiers with a valid check digit. Never write an identifier to disk.
    code = re.sub(r"[\s.\-]", "", str(value or "")).upper()
    if not re.fullmatch(r"[1-9]\d{6,7}[0-9K]", code):
        return None
    total = sum(int(n)*(2 + i%6) for i,n in enumerate(reversed(code[:-1])))
    if "0123456789K"[(-total)%11] == code[-1]:
        return code
    return None


def link_subjects(groups, samples, reviews, index, current):
    # Hospital placeholders can be shared by unrelated controls. Match only on concordant records.
    linked = defaultdict(list)
    for group, entries in groups.items():
        record = index[entries[0]["library_id"]]
        workbook = current.get(record["codigo_muestra"].strip().upper(), {})
        subject = valid_identifier(record["RUT"])
        if subject and subject == valid_identifier(workbook.get("RUT")):
            linked[subject].append(group)
    candidates = {s["alias"]:s for s in samples}
    groups_by_code = {}
    for same in linked.values():
        sexes = {candidates[group]["biological_sex"] for group in same} - {""}
        if len(sexes) < 2:
            for group in same:
                groups_by_code[group] = min(same)
    path = OUT / "protocol_audit/subject_aliases.tsv"
    codes = {r["specimen"]:r["donor"] for r in table(path)} if path.exists() else {}
    if not codes:
        stable = {group:"U"+secrets.token_hex(12) for group in set(groups_by_code.values())}
        codes = {specimen:stable[k] for specimen,k in groups_by_code.items()}
        save(path,[dict(specimen=k, donor=v) for k,v in sorted(codes.items())])
    require(set(codes)==set(groups_by_code), "Review changed donor evidence")
    require(len(set(codes.values()))==len(set(groups_by_code.values())) and
            all(re.fullmatch("U[0-9a-f]{24}", value) and value==codes[groups_by_code[group]]
                for group,value in codes.items()), "Donor mappings have changed")
    for r in reviews:
        group = r["specimen"]
        if group in codes:
            candidates[group]["subject_id"] = codes[group]
            r["donor_link"] = "matching_records"
    return len(codes),len(set(codes.values()))


def save_csv(name, rows):
    require(rows, "No worksheet rows")
    with tempfile.NamedTemporaryFile("w", dir=DEST, delete=False, newline="") as f:
        w = csv.DictWriter(f, list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    Path(f.name).replace(DEST / name)


def pod_metadata(file):
    # POD5 stores the run information as a separate Arrow table. Skip all signal and read IDs.
    with (ROOT/file).open("rb") as f, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as data:
        bounds = [m.start() for m in re.finditer(b"ARROW1", data)]
        require(len(bounds) == 6, "Unexpected POD5 structure")
        raw = data[bounds[2]:bounds[3]+6]
    names = ["sequencer_position_type", "flow_cell_product_code", "sequencing_kit"]
    runs = pa.ipc.open_file(pa.BufferReader(raw)).read_all().select(names).to_pylist()
    values = {tuple(q[n] for n in names) for q in runs}
    require(len(values) == 1, "Review mixed run configurations")
    return values.pop()


def lane_count(record, aliases, ffpe):
    name = "ffpe_observations_json" if ffpe else "illumina_fresh_observations_json"
    obs, = json.loads(record[name])
    lanes = obs["source_lanes" if ffpe else "raw_lanes"]
    counts = []
    for end in ("R1", "R2"):
        sizes = [int(x["source_bytes"]) if ffpe else Path(x["current_paths"]["lane_file"]).stat().st_size
                 for x in lanes if (x if ffpe else x["source_row"])["read"] == end]
        pair, = [int(x["bytes"]) for x in aliases if x["kind"] == end]
        require(sizes and sum(sizes) == pair, "Merged read sizes differ from recorded lanes")
        counts.append(len(sizes))
    require(counts[0] == counts[1], "Unpaired input")
    return counts[0]


def specimen_rows(group, rows, index, current, cna, scope):
    records = [index[r["library_id"]] for r in rows]
    require(len({r["record_id"] for r in records}) == 1, "Review platform grouping")
    record = records[0]
    ids = [r["library_id"] for r in rows]
    labels = {cna[x]["specimen_compartment"] for x in ids if x.startswith("ONT:")}
    labels = labels or {cna[x]["specimen_compartment"] for x in ids}
    require(len(labels) == 1, "Discordant sample material")
    tissue = "cell-free DNA" if any(r["library"] in scope for r in rows) else labels.pop()
    roles = {cna[x]["analysis_role"] for x in ids}
    require(len(roles) == 1, "Discordant study role")
    control = roles == {"control"}
    workbook = current.get(record.get("codigo_muestra","").strip().upper(), {})
    sex = {"MASCULINO":"male", "FEMENINO":"female"}.get(str(workbook.get("sexo") or "").strip().upper(), "")
    # Platform pairs share a specimen alias. A specimen alias does not establish subject identity.
    sample = dict(alias=group, biological_sex=sex, subject_id="", phenotype="Control" if control else "Clinical sample",
                  case_control="control" if control else "case", organism_part=tissue)
    old = record.get("consentimiento_informado","").strip().upper()
    new = str(workbook.get("consentimiento_informado") or "").strip().upper()
    dated = isinstance(workbook.get("fecha_consentimiento_informado"), (date, datetime))
    require(old in {"","SI","NO"} and new in {"","SI","NO"}, "Unexpected consent field")
    if old == "SI" and new == "SI" and dated:
        evidence = "concordant_yes"
    elif new == "SI" and old == "NO":
        evidence = "resolve_conflict"
    elif new == "SI" and dated:
        evidence = "workbook_only_yes"
    elif new == "SI":
        evidence = "yes_check_date"
    elif all(r["collection"]=="FFPE" for r in rows):
        evidence = "check_archival_waiver"
    else:
        evidence = "check_consent_or_waiver"
    review = dict(specimen=group, libraries=len(rows), material=tissue, paper_record=old or "blank",
                  workbook=new or "unlinked_or_blank", dated=dated, review=evidence,
                  donor_link="requires_reconciliation", status="hold")
    return sample, review


def main():
    os.umask(0o077)
    require(not OUT.is_symlink() and not OUT.stat().st_mode & 0o077, "Private workspace required")
    DEST.mkdir(mode=0o700, exist_ok=True)
    require(not DEST.is_symlink() and not DEST.stat().st_mode & 0o077, "Unsafe metadata directory")
    schemas = yaml.safe_load(SPEC.read_text())["components"]["schemas"]
    for kind, data in (("Submission",{"title":TITLE}),("Study",STUDY)):
        jsonschema.Draft202012Validator(schemas[kind+"Request"]).validate(data)
        (DEST/(kind.lower()+".json")).write_text(json.dumps(data, indent=2)+"\n")
    index, current = registry()
    key = table(OUT / "key.tsv")
    grouped = defaultdict(list)
    for r in key:
        grouped[r["specimen"]].append(r)
    require(len(grouped)==57 and len(key)==64, "Reconcile study size")
    cna = {r["library_id"]:r for r in table(ROOT / "Fig1/source_data/cna_summary.tsv")}
    scope = {r["library"] for r in table(OUT / "scope_review.tsv") if r["proposed_set"]=="exclude_cell_free"}
    require(len(scope)==1, "Check the full-study inventory")
    samples, reviews = [], []
    for group, entries in sorted(grouped.items()):
        sample, review = specimen_rows(group, entries, index, current, cna, scope)
        samples.append(sample)
        reviews.append(review)

    linked, donors = link_subjects(grouped,samples,reviews,index,current)
    payloads = defaultdict(list)
    checked = {r["name"]: r for r in table(OUT / "original_checksums.tsv")}
    for r in table(OUT / "originals.tsv"):
        require(r["bytes"]==checked[r["name"]]["bytes"], "File size changed")
        payloads[r["library"]].append(r)

    experiments, runs, files = [], [], []
    for r in sorted(key, key=lambda z:z["library"]):
        lib = r["library"]
        items = payloads[lib]
        ont = r["collection"]=="ONT"
        nlanes = "" if ont else lane_count(index[r["library_id"]], items, r["collection"]=="FFPE")
        batches = defaultdict(list)
        for x in items:
            require(x["specimen"]==r["specimen"], "File linked to a different specimen")
            batches[x["acquisition"]].append(x)
        configs = set()
        for i, (_, lot) in enumerate(batches.items(), 1):
            if ont:
                candidate = min((x for x in lot if x["kind"]=="pod5_pass"),key=lambda x:int(x["bytes"]))
                configs.add(pod_metadata(candidate["original"]))
            fastq = [x for x in lot if x["kind"] in {"fastq_pass","R1","R2"}]
            require(fastq if ont else sorted(x["kind"] for x in fastq)==["R1","R2"],"Read layout mismatch")
            run = f"{lib}_acq{i}"
            runs.append(dict(local_acquisition=run, library_name=lib, sample_alias=r["specimen"],
                             run_file_type="FASTQ", sequence_files=len(fastq), recorded_lanes=nlanes,
                             experiment_provisional_id="", sample_provisional_id="", inbox_file_ids=""))
            for x in lot:
                files.append(dict(local_acquisition=run, sample_alias=r["specimen"], library_name=lib,
                                  file=x["name"]+".c4gh", role=x["kind"], bytes=x["bytes"],
                                  source_md5=checked[x["name"]]["md5"],
                                  use="primary" if x in fastq else "separate_review", status="hold"))
        if ont:
            require(len(configs)==1, "Resolve acquisition configurations")
            model, flowcell, kit = configs.pop()
            require((model,flowcell,kit)==("MinION Mk1D","FLO-MIN114","sqk-rbk114-24"),
                    "Review new instrument metadata")
        else:
            model = flowcell = kit = ""
        experiments.append(dict(library_name=lib,
                                design_description="Low-pass whole-genome sequencing of human DNA",
                                platform="Oxford Nanopore" if ont else "Illumina", model_evidence=model,
                                flowcell_type=flowcell, kit=kit, library_layout="SINGLE" if ont else "PAIRED",
                                library_strategy="WGS", library_source="GENOMIC", library_selection="",
                                instrument_model_id="", study_provisional_id=""))

    require(len(runs)==72 and len(files)==len(checked)==len(set(x["file"] for x in files)),
            "Reconcile original acquisition records")
    require(sum(x["use"]=="primary" for x in files)==677,"Check primary FASTQs")
    require(len({x["local_acquisition"] for x in files})==len(runs),"Unlinked runs")
    for kind, data in [("Sample",samples),("Experiment",experiments),("Run",runs)]:
        require(set(schemas[kind+"Request"]["required"]) <= (set(data[0]) | {"files"}),
                "EGA API required fields have changed")
    save_csv("samples_review.csv", samples)
    save_csv("experiments_review.csv", experiments)
    save_csv("acquisitions_review.csv", runs)
    save(DEST/"files.tsv",files)
    save(OUT/"protocol_audit/consent_review.tsv",reviews)
    save(OUT/"protocol_audit/specimen_lookup.tsv", [dict(specimen=x["specimen"],
         coded_libraries=";".join(v["library_id"] for v in grouped[x["specimen"]]),
         consent_review=x["review"], donor_link=x["donor_link"]) for x in reviews])
    result = dict(samples=len(samples), libraries=len(experiments), acquisition_groups=len(runs),
                  source_files=len(files), primary_fastqs=sum(x["sequence_files"] for x in runs),
                  specimens_with_donor_link=linked, distinct_linked_donors=donors,
                  specimens_without_recorded_sex=sum(not x["biological_sex"] for x in samples),
                  consent_checks=Counter(x["review"] for x in reviews),
                  state="local_only",uploaded_files=0)
    (DEST/"review.json").write_text(json.dumps(result,indent=2)+"\n")
    print(json.dumps(result))


if __name__=="__main__":
    main()
