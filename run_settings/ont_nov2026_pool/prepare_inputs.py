"""Register the two acquisitions, retain their demultiplexed reads and select raw parents for recall."""
import csv
import hashlib
import json
import os
import re
from collections import Counter, defaultdict
from pathlib import Path


HERE = Path(__file__).resolve().parent
PAPER = HERE.parents[1]
RAW = PAPER / "raw_data/ONT"
OUT = HERE / "state"
WORKBOOK = PAPER.parent/"patient_database_2026/Base_datos_trazabilidad_oncotracer_ai_unificada.xlsx"
DISK = Path("LocalDiska30a305dcdbb2ad4")
RUNS = ("TA1_TB2_OC3_TD4_TF5_F6_G7_H8_26_11_2026", "A17_OC18_B18_LIV01_C19_LIV06_D20_LIV06_2")
SAMPLES = ("LocalStudyb1a73ff28f3cb092","LocalStudy25ac5e8eb7a4f78c","LocalStudyd4d18d1dae85e9f0","LocalStudyf17b31d2f47a7a41","LocalStudya9763b8e43140eca","LocalStudyf9d1179569eaaa41","LocalStudyf7cf9255a40ea274","LocalStudya329cde0f7334ce2")
POSITIONS = ("A1","B2","C3","D4","LocalLocal2a9e7f04d339fba9","F6","G7","H8")
TUMORS = {"LocalStudyb1a73ff28f3cb092":"TUMOR_BULBOMEDULAR","LocalStudy25ac5e8eb7a4f78c":"TUMOR_MESENCEFÁLICO","LocalStudyf17b31d2f47a7a41":"TUMOR_CEREBRAL","LocalStudya9763b8e43140eca":"TUMOR_CEREBRAL"}


def stamp(path):
    path=Path(path).resolve()
    with path.open("rb") as f: h=hashlib.file_digest(f,"sha256").hexdigest()
    return dict(path=str(path),bytes=path.stat().st_size,sha256=h)


def save(path,data):
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(path.suffix+".tmp")
    tmp.write_text(json.dumps(data,indent=2,ensure_ascii=False)+"\n")
    tmp.replace(path)


def table(path, rows, sep="\t"):
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(path.suffix+".tmp")
    with tmp.open("w",newline="") as f:
        writer=csv.DictWriter(f,list(rows[0]),delimiter=sep)
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)


def clinical():
    from openpyxl import load_workbook
    book=load_workbook(WORKBOOK,read_only=True,data_only=True)
    rows=book["oncotracer_ai"].values
    header=list(next(rows))
    selected={}
    for number,values in enumerate(rows,2):
        sid=values[header.index("codigo_muestra")]
        if sid not in SAMPLES:continue
        if sid in selected:raise ValueError("Duplicate sample code in the clinical workbook")
        specimen=values[header.index("tipo_muestra")]
        if sid in TUMORS:
            if specimen!=TUMORS[sid]:raise ValueError("CNS specimen source changed for "+sid)
            organ,domain,dx="CNS","CNS","CNS tumor"
        elif sid=="LocalStudyd4d18d1dae85e9f0":
            if specimen!="MEDULA_OSEA":raise ValueError("Marrow specimen source changed")
            organ,domain,dx="Bone marrow","blood","Acute lymphoblastic leukemia"
        else:
            organ,domain,dx="Peripheral blood","blood","Normal donor"
        i=SAMPLES.index(sid)
        selected[sid]=dict(sample=sid,position=POSITIONS[i],barcode=f"barcode{i+1:02}",specimen=organ,
                           domain=domain,diagnosis=dx,status="normal" if sid.startswith("CTRL-") else "tumor",
                           provisional_name=sid.startswith("CTRL-"),workbook_row=number,
                           workbook_specimen=specimen or "",clinical_source="workbook and investigator, 4 Dec 2026")
    book.close()
    if sorted(selected)!=sorted(SAMPLES):raise ValueError("Missing clinical accession")
    return selected


def acquisition_copy(run, kind, barcode, filename):
    return PAPER / "raw_data/ONT_acquisitions" / run / kind / barcode / filename


def link(original, dest, paper_copy=None):
    if dest.is_symlink() and dest.resolve() == original.resolve():
        return
    if paper_copy is not None and paper_copy.is_file():
        if dest.is_symlink() and dest.resolve() == paper_copy.resolve():
            if stamp(original)["sha256"] == stamp(paper_copy)["sha256"]:
                return
            raise ValueError("Paper copy differs from the original: " + str(dest))
    if dest.exists() or dest.is_symlink():
        raise ValueError("Input link collision: " + str(dest))
    dest.symlink_to(original)


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    registry=clinical()
    table(OUT/"specimens.tsv",list(registry.values()))
    files=[]; contribution=[]; run_meta=[]
    # Keep each raw parent only once for the new basecall. A split parent assigned to
    # different numbered barcodes cannot identify one patient's entire raw molecule.
    parents={}; conflicts=set(); reported=defaultdict(set)
    for name in RUNS:
        root, = (DISK/name/name).glob("202611*")
        sheet,=root.glob("sample_sheet_*.csv")
        with sheet.open() as f: run,=csv.DictReader(f)
        rid=run["protocol_run_id"]
        if run["flow_cell_id"]!="FBH14009" or run["kit"]!="SQK-RBK114-24":raise ValueError("Unexpected sequencing run")
        summary,=root.glob("sequencing_summary_*.txt")
        run_meta.append(dict(run=rid,flow_cell=run["flow_cell_id"],input=stamp(sheet),summary=str(summary),summary_bytes=summary.stat().st_size))
        bybarcode={r["barcode"]:sid for sid,r in registry.items()}
        for sid,r in registry.items():
            bc=r["barcode"]
            for kind,suffix in (("fastq_pass",".fastq.gz"),("pod5_pass",".pod5"),("bam_pass",".bam")):
                originals=sorted((root/kind/bc).glob("*"+suffix))
                if not originals:raise ValueError(f"Empty {rid} {kind} {bc}")
                out=OUT/"signal_inputs"/sid if kind=="pod5_pass" else RAW/sid/kind
                out.mkdir(parents=True,exist_ok=True)
                if kind=="pod5_pass":
                    # MinKNOW sometimes puts a split parent in the mixed raw-signal bin.
                    # Only the explicit per-sample ID list is passed to Dorado.
                    originals.extend(sorted((root/kind/"mixed").glob("*"+suffix)))
                for o in originals:
                    if rid[:8] not in o.name:raise ValueError("Missing run identifier in file name")
                    dest=out/o.name
                    local = acquisition_copy(rid, kind, bc, o.name) if o.parent.name == bc else None
                    link(o, dest, local)
                    files.append(dict(sample=sid,position=r["position"],barcode=bc,run=rid,
                                      kind=kind,source_folder=o.parent.name,source=str(o),pooled_path=str(dest),
                                      bytes=o.stat().st_size,mtime_ns=o.stat().st_mtime_ns))
        n=Counter();bases=Counter()
        # Packed UUID keys avoid storing case identifiers in the paper's metadata.
        with summary.open() as f:
            col=next(f).rstrip().split("\t")
            fields={k:col.index(k) for k in ("parent_read_id","read_id","run_id","barcode_arrangement","passes_filtering","filename_fastq","filename_pod5","sequence_length_template")}
            for line in f:
                r=line.rstrip("\r\n").split("\t")
                if r[fields["passes_filtering"]].upper()!="TRUE":continue
                bc=r[fields["barcode_arrangement"]]
                if not re.fullmatch("barcode[0-9]{2}",bc):continue
                parent=r[fields["parent_read_id"]]
                key=bytes.fromhex(parent.replace("-",""))
                token=(rid,bc)
                prior=parents.setdefault(key,token)
                if prior!=token:conflicts.add(key)
                if bc not in bybarcode:continue
                if r[fields["run_id"]]!=rid:raise ValueError("Read belongs to a different acquisition")
                sid=bybarcode[bc]
                n[sid]+=1;bases[sid]+=int(r[fields["sequence_length_template"]])
                reported[(sid,rid)].add(r[fields["filename_fastq"]])
        for s in SAMPLES:
            source_names={Path(x["source"]).name for x in files if x["sample"]==s and x["run"]==rid and x["kind"]=="fastq_pass"}
            if not n[s] or reported[(s,rid)]!=source_names:raise ValueError("Passed FASTQ inventory differs from MinKNOW for "+s)
            contribution.append(dict(sample=s,position=registry[s]["position"],barcode=registry[s]["barcode"],
                                     run=rid,passed_reads=n[s],passed_bases=bases[s]))
    ids=defaultdict(list)
    for key,(rid,bc) in parents.items():
        if key not in conflicts and bc in bybarcode:
            h=key.hex()
            ids[(bybarcode[bc],rid)].append(f"{h[:8]}-{h[8:12]}-{h[12:16]}-{h[16:20]}-{h[20:]}")
    for row in contribution:
        row["unique_raw_parents_for_recall"]=len(ids[(row["sample"],row["run"])])
    for s in SAMPLES:
        output=OUT/"parent_ids"/(s+".txt"); output.parent.mkdir(exist_ok=True)
        raw=sorted(i for (sid,_),keys in ids.items() if sid==s for i in keys)
        if not raw or len(raw)!=len(set(raw)):raise ValueError("Incorrect raw parent pooling")
        tmp=output.with_suffix(".tmp");tmp.write_text("\n".join(raw)+"\n");tmp.replace(output)
    table(OUT/"raw_files.tsv",files)
    table(OUT/"run_contributions.tsv",contribution)
    save(OUT/"pooled_inputs.json",dict(workbook=stamp(WORKBOOK),specimens=stamp(OUT/"specimens.tsv"),
         data=stamp(OUT/"raw_files.tsv"),counts=stamp(OUT/"run_contributions.tsv"),runs=run_meta,
         sources=[stamp(OUT/"parent_ids"/(s+".txt")) for s in SAMPLES],conflicting_raw_parents_all_barcodes=len(conflicts),
         scope="MinKNOW pass reads, two acquisitions on FBH14009, barcode01–barcode08 only. Each patient is one pooled library."))
    print("Pooled eight coded samples in two acquisitions.",flush=True)


if __name__=="__main__":
    main()
