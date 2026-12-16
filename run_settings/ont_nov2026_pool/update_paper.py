"""Refresh the paper from completed native outputs and verify membership before recording each figure."""
import csv
import fcntl
import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path
from prepare_inputs import HERE,OUT,PAPER,SAMPLES,save,stamp

FIGURES={
    "Fig1":("Figure_1",["bash","Fig1/make_figure1.sh","--resume"]),
    "Fig2":("Figure_2",["bash","Fig2/make_figure2.sh"]),
    "Supp1":("Supplementary_Figure_1",["bash","Supp1/make_supp1.sh"]),
    "Supp2":("Supplementary_Figure_2",["bash","Supp2/make_supp2.sh"]),
    "Fig3":("Figure_3",["bash","Fig3/make_figure3.sh","--render-only"]),
    "Supp5":("Supplementary_Figure_5",["bash","Supp5/make_supp5.sh","--recompute"])
}


def status(stage,**extra):
    save(OUT/"paper_refresh_status.json",dict(stage=stage,updated=time.strftime("%F %T %z"),**extra))


def verify_pdf(pdf):
    info=subprocess.check_output(["pdfinfo",str(pdf)],text=True)
    pages = (json.loads((pdf.parent/"strong_fusions/figure_manifest.json").read_text())["atlas_pages"]
             if pdf.parent.name == "Supp1" else 1)
    if pages < 1 or not re.search(rf"^Pages:\s+{pages}\s*$", info, re.M):
        raise ValueError("Unexpected figure page count: " + str(pdf))
    return stamp(pdf)


def run(label,argv):
    with (OUT/(label+".log")).open("a") as f:
        print(time.strftime("%F %T %z"),list(map(str,argv)),file=f,flush=True)
        subprocess.run(list(map(str,argv)),cwd=PAPER,check=True,stdout=f,stderr=subprocess.STDOUT)


def wait_for(paths,label):
    while True:
        missing=[str(p) for p in paths if not p.is_file()]
        if not missing:return
        status(label,waiting_for=missing)
        time.sleep(45)


def figure(folder, report_status=True):
    with (OUT / ("." + folder + ".refresh.lock")).open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        return build_figure(folder, report_status)


def build_figure(folder, report_status):
    base=PAPER/folder;stem,cmd=FIGURES[folder];pdf=base/(stem+".pdf")
    record=OUT/(folder.lower()+"_updated.json")
    if record.exists() and pdf.exists() and json.loads(record.read_text()).get("pdf")==stamp(pdf):return
    if report_status:
        status("updating_"+folder)
    backup=OUT/"prior_paper_exports"/folder
    backup.mkdir(parents=True,exist_ok=True)
    expected = [base/(stem+ext) for ext in (".pdf",".svg",".png","_legend.txt")]
    expected += [base/"index.html",base/"provenance/subpanels.json"]
    expected += list((base/"subpanels").glob(stem+"_*"))
    if folder=="Supp1":
        expected += [base/"strong_fusions/figure_manifest.json"]
        expected += list((base/"strong_fusions/pages").glob("*"))
    for source in expected:
        target=backup/source.relative_to(base)
        if source.is_file() and not target.exists():
            target.parent.mkdir(parents=True,exist_ok=True)
            shutil.copy2(source,target)
    try:
        if folder=="Supp1":run("fusion_screen",["bash","Supp1/run_fusions.sh","--scan","--threads","8"])
        run(folder,cmd);measured=verify_pdf(pdf)
        membership=None
        if folder in ("Fig1","Fig2","Supp2"):
            location={"Fig1":"source_data/library_metadata.tsv","Fig2":"source_data/library_inventory.tsv",
                      "Supp2":"inputs/library_inventory.tsv"}[folder]
            membership=base/location
            with membership.open() as f:
                ids=[r["library_id"] for r in csv.DictReader(f,delimiter="\t")]
            if len(ids)!=len(set(ids)) or not {"ONT:"+s for s in SAMPLES}.issubset(ids):
                raise ValueError("November specimens missing from "+folder)
        if folder=="Supp1":
            membership=base/"results/latest/run_manifest.json"
            m=json.loads(membership.read_text())
            if not m["cohort_complete"]:raise ValueError("The fusion cohort screen is incomplete")
            with (base/"results/latest/sample_inventory.csv").open() as stream:
                ids={r["library_id"] for r in csv.DictReader(stream)}
            if not {"ONT:"+s for s in SAMPLES}.issubset(ids):raise ValueError("Incomplete fusion inventory")
        save(record,dict(pdf=measured,source=stamp(membership) if membership else None,
                         cohort="New pooled sequencing libraries" if folder!="Fig3" else "Matched lymphoma H&E cases"))
    except BaseException:
        generated=list((base/"subpanels").glob(stem+"_*"))
        if folder=="Supp1":
            generated+=list((base/"strong_fusions/pages").glob("*"))
        for item in generated:
            if item.is_file() and item.suffix in {".pdf",".png",".svg"} and not (backup/item.relative_to(base)).exists():
                item.unlink()
        for old in backup.rglob("*"):
            if old.is_file():
                path=base/old.relative_to(backup)
                path.parent.mkdir(parents=True,exist_ok=True)
                restored=path.with_name(path.name+".restore")
                shutil.copy2(old,restored);restored.replace(path)
        raise


def verified_paper_inputs():
    registry_path = OUT / "registry_update.json"
    registry = json.loads(registry_path.read_text())
    book = registry["paper_workbook"]["file"]
    if (book != stamp(PAPER / "metadata/original_database.xlsx") or book["sha256"] != registry["workbook"]["sha256"]
            or set(registry["samples"]) != set(SAMPLES)):
        raise ValueError("The paper workbook differs from the registered clinical source")
    for item in registry["registries"]:
        if item != stamp(item["path"]):
            raise ValueError("The paper registry changed after intake")
    archive_path = OUT / "paper_raw_archive.json"
    archive = json.loads(archive_path.read_text())
    if (set(archive["samples"]) != set(SAMPLES) or {r["sample"] for r in archive["signal"]} != set(SAMPLES)
            or len(archive["runs"]) != 2 or stamp(archive["manifest"]["path"]) != archive["manifest"]):
        raise ValueError("Incomplete raw data in the paper archive")
    with Path(archive["manifest"]["path"]).open() as f:
        rows = list(csv.DictReader(f, delimiter="\t"))
    if len(rows) != archive["file_count"] or sum(int(r["bytes"]) for r in rows) != archive["instrument_bytes"]:
        raise ValueError("Raw-file counts differ from the checked archive")
    for row in rows:
        local = PAPER / row["paper_file"]
        if local.is_symlink() or not local.is_file() or local.stat().st_size != int(row["bytes"]) or (PAPER / row["pooled_path"]).resolve() != local:
            raise ValueError("Missing archived raw data for " + row["sample"])
    return {"registry": stamp(registry_path), "paper_workbook": book, "raw_archive": stamp(archive_path)}


def main():
    with (OUT/".paper_refresh.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        wait_for([OUT/"oncotracer_completed.json", OUT/"features/all_eight.json", OUT/"paper_raw_archive.json"],
                 "waiting_for_oncotracer_and_paper_inputs")
        paper_inputs = verified_paper_inputs()
        if not (OUT/"clinical_sources.json").exists():
            status("assembling_clinical_sources")
            run("clinical_sources",[sys.executable,HERE/"clinical_sources.py"])
        for key in ("Fig1","Fig2","Supp1","Supp2","Fig3"):figure(key)
        refit=PAPER/"Fig4/blood_strategies/post_download_refit/run_20261204/publication_complete.json"
        wait_for([refit],"waiting_for_validated_refit_and_methylation_figures")
        with (PAPER/"Fig4/read_attention/source_data/cohort_assignments.tsv").open() as f:
            rows=list(csv.DictReader(f,delimiter="\t"))
        actual={s:{r["atlas"] for r in rows if r["sample"]==s} for s in SAMPLES}
        for i,s in enumerate(SAMPLES):
            expected={"Tian7","Zhou38"} if i in (0,1,3,4) else {"Blood17"}
            if actual[s]!=expected:raise ValueError("Wrong clinical atlas assignments for "+s)
        figure("Supp5")
        pdfs=[verify_pdf(PAPER/k/(v[0]+".pdf")) for k,v in FIGURES.items()]
        pdfs.extend(verify_pdf(PAPER/k/(n+".pdf")) for k,n in (("Fig4","Figure_4"),("Supp3","Supplementary_Figure_3"),("Supp4","Supplementary_Figure_4")))
        panel_receipts = []
        for item in pdfs:
            pdf = Path(item["path"])
            binding = pdf.parent/"provenance/subpanels.json"
            data = json.loads(binding.read_text())
            if (data["source_sha256"] != item["sha256"] or data["legend_sha256"] != stamp(pdf.parent/data["legend"])["sha256"]
                    or any(stamp(pdf.parent/"subpanels"/name)["sha256"] != digest for name,digest in data["files"].items())):
                raise ValueError("Outdated panel exports: " + pdf.parent.name)
            panel_receipts.append(stamp(binding))
        intake=json.loads((OUT/"oncotracer_completed.json").read_text())
        results=Path(intake["project"])/"results"
        native=[stamp(results/p) for p in ("07_methylation/methylation_status.json","08_variants/variant_status.json")]
        run("supplementary_tables",[PAPER/"Fig4/env/bin/python", PAPER/"run_settings/paper_figures/supplementary_tables.py"])
        table_directory=PAPER/"Supplementary_Tables"
        numbered=sorted(table_directory.glob("Supp_Table*.csv"),key=lambda path:int(path.stem.removeprefix("Supp_Table")))
        table_outputs=[stamp(path) for path in numbered]
        save(OUT/"paper_complete.json",dict(supplementary_tables=table_outputs,samples=list(SAMPLES),figures=pdfs,routes={s:sorted(r) for s,r in actual.items()},
                                             clinical=stamp(OUT/"oncotracer_completed.json"),native=native,refit=stamp(refit),paper_inputs=paper_inputs,subpanels=panel_receipts))
        status("complete",receipt=str(OUT/"paper_complete.json"))


if __name__=="__main__":
    try:main()
    except Exception as exc:
        status("failed",error=str(exc))
        raise
