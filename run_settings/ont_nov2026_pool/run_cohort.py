"""Prepare the paper callset and run OncoTracer 6.3 on the eight pooled libraries."""
import csv
import fcntl
import gzip
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pysam
from prepare_inputs import HERE, OUT, PAPER, RAW, SAMPLES, save, stamp, table, clinical
from paper_cohort import release_image, verify_native_tables

MODEL = "dna_r10.4.1_e8.2_400bps_sup@v5.2.0"
MOD = MODEL + "_5mCG_5hmCG@v2"
BASE = PAPER/"Fig4/cpg_calling"
MODELS = BASE/"raw_data/dorado_sup52/models"
INDEX = BASE/"inputs/hg38_lr_hq.mmi"
PODPY = PAPER.parent/"tools/ont-pod5-env/bin/python"
CLI = RAW/"oncotracer-env/bin/oncotracer"
PROJECT = PAPER/"oncotracer_outputs/ONT_Nov2026"
CACHE = PAPER/"oncotracer_outputs/nov2026_reference_cache"



def status(step, **values):
    save(OUT/"analysis_status.json",dict(step=step,pid=os.getpid(),updated=time.strftime("%F %T %z"),**values))


def select(sid):
    # The initial sample extraction may already be running when the orchestrator starts.
    lock=OUT/"signal"/(sid+".lock")
    lock.parent.mkdir(parents=True,exist_ok=True)
    with lock.open("a") as f:
        fcntl.flock(f,fcntl.LOCK_EX)
        if (OUT/"signal"/(sid+".json")).exists() and (RAW/sid/"pod5_pass"/(sid+".pod5")).is_file():return
        subprocess.run([str(PODPY),str(HERE/"select_signal.py"),sid],check=True)


def recall(sid):
    output=RAW/sid/"modified_bam"
    output.mkdir(exist_ok=True)
    out=OUT/"basecalls"/sid
    out.mkdir(parents=True,exist_ok=True)
    target=output/(sid+"_combined.mod.sorted.bam")
    fastq_dir=RAW/sid/"sup52/fastq_pass"
    fastq_dir.mkdir(parents=True,exist_ok=True)
    fastq=fastq_dir/(sid+"_sup52.fastq.gz")
    done=out/"completed.json"
    if done.exists():
        saved=json.loads(done.read_text())
        if all(Path(item["path"]).is_file() and stamp(item["path"])==item for item in saved["outputs"]):
            return target,fastq
    ref=json.loads((BASE/"inputs/hg38_lr_hq.json").read_text())
    if INDEX.stat().st_size!=ref["output"]["bytes"]:raise ValueError("Incompatible hg38 basecalling index")
    cmd=["dorado","basecaller",str(MODELS/MODEL),str(RAW/sid/"pod5_pass"/(sid+".pod5")),
         "--modified-bases-models",str(MODELS/MOD),"--modified-bases-threshold","0","--emit-moves",
         "--disable-read-splitting","--reference",str(INDEX),"--mm2-opts","-x lr:hq",
         "--device","cuda:0","--batchsize","128"]
    stage=output/(sid+".sorting.bam")
    called=out/"aligned.json"
    if not called.exists() or not target.exists():
        with (out/"dorado.log").open("a") as log:
            process=subprocess.Popen(cmd,stdout=subprocess.PIPE,stderr=log)
            try:
                sorter=subprocess.run(["samtools","sort","-@","6","-m","1G","-o",str(stage),"-"],stdin=process.stdout,stderr=log)
            finally:
                process.stdout.close()
            ret=process.wait()
            if ret or sorter.returncode:raise RuntimeError(f"{sid} Dorado={ret} samtools sort={sorter.returncode}")
        subprocess.run(["samtools","quickcheck","-v",str(stage)],check=True)
        subprocess.run(["samtools","index","-@", "4",str(stage)],check=True)
        stage.replace(target);Path(str(stage)+".bai").replace(Path(str(target)+".bai"))
        save(called,dict(command=cmd,reference=ref["output"],source=stamp(OUT/"signal"/(sid+".json"))))
    signal=json.loads((OUT/"signal"/(sid+".json")).read_text())
    requested=set((OUT/"parent_ids"/(sid+".txt")).read_text().splitlines())
    seen=set();modified=0;aligned=0;bases=0;groups={}
    temporary=fastq.with_suffix(".building.gz")
    with pysam.AlignmentFile(target,"rb",threads=3) as bam,temporary.open("wb") as dest,gzip.GzipFile(fileobj=dest,mode="wb",compresslevel=3,mtime=0) as fout:
        read_groups={row["ID"]:row for row in bam.header.to_dict().get("RG",[])}
        if not read_groups or not all(MODEL in (r.get("DS","")+" "+r["ID"]) for r in read_groups.values()):
            raise ValueError("BAM lacks the expected super-accuracy model metadata")
        for r in bam:
            if r.is_secondary or r.is_supplementary:continue
            read=r.query_name
            if read in seen or read not in requested:raise ValueError("Duplicate or foreign raw read in "+sid)
            seen.add(read)
            seq=r.get_forward_sequence()
            val=r.get_forward_qualities()
            if not seq or val is None or len(seq)!=len(val):raise ValueError("Missing primary sequence or base quality")
            rg=r.get_tag("RG")
            if rg not in read_groups:raise ValueError("Unknown acquisition group in recall")
            groups[rg]=groups.get(rg,0)+1
            mods=r.get_tag("MM") if r.has_tag("MM") else ""
            modified+=int("C+" in mods and r.has_tag("ML"))
            aligned+=int(not r.is_unmapped);bases+=len(seq)
            header=f"@{read} basecall_model_version_id={MODEL} sample_id={sid} read_group={rg}\n"
            fout.write(header.encode()+seq.encode()+b"\n+\n"+pysam.array_to_qualitystring(val).encode()+b"\n")
    if min(aligned,modified)==0 or len(seen)>signal["available"] or len(groups)<2:
        raise ValueError("Incomplete pools or missing clinical methylation evidence: "+sid)
    temporary.replace(fastq)
    missing=sorted(requested-seen)
    missing_path=out/"molecules_not_emitted.txt"
    if missing:missing_path.write_text("\n".join(missing)+"\n")
    save(done,dict(sample=sid,basecaller=MODEL,modification_model=MOD,inputs=[stamp(called),stamp(OUT/"parent_ids"/(sid+".txt"))],
                   emitted_reads=len(seen),requested=len(requested),missing=len(missing),bases=bases,
                   called_with_modification_tags=modified,mapped=aligned,read_groups=groups,
                   outputs=[stamp(p) for p in (target,Path(str(target)+".bai"),fastq)]))
    return target,fastq


def checked_workflow(project, sample_ids, required_branches, since=None):
    """Reuse a native terminal result only when every missing estimate has a measured QC reason."""
    sys.path.insert(0,str(PAPER/"oncotracer_v6_3"))
    from oncotracer_cli.cna_quality import REASONS
    from oncotracer_cli.run_completion import published_completion, published_native_partial

    root=project/"results"
    config=project/"config/run.yml"
    evidence=stamp(config)
    finished=published_completion(root,evidence["sha256"],since)
    if finished is None:
        raise ValueError("A current, manifest-verified OncoTracer result is required")
    directory=root/"06_workflow_summary"
    summary=json.loads((directory/"workflow_summary.json").read_text())
    outcome=summary["workflow_status"]
    if outcome not in {"complete","partial_failure"} or (outcome=="partial_failure" and
        not published_native_partial(root,evidence["sha256"],since)):
        raise ValueError("OncoTracer did not produce a finalized native result")
    by_branch=finished["branches"]
    samples=set(sample_ids)
    if (set(summary["input_samples"])!=samples or len(summary["input_samples"])!=len(samples)
            or set(by_branch)!=set(required_branches) or finished["outstanding_cohort_work"]):
        raise ValueError("Wrong native cohort, missing branches, or unfinished cohort outputs")

    with (directory/"cna_assessment.tsv").open() as f:
        rows=list(csv.DictReader(f,delimiter="\t"))
    if len(rows)!=len(samples) or {r["sample"] for r in rows}!=samples:
        raise ValueError("Expected one native copy-number assessment per specimen")
    valid_reasons={value for key,value in REASONS.items() if key!="requires_coverage_recheck"}
    cna_limits={}
    for row in rows:
        if row["assessment"]=="not_assessable" and row["reason"] in valid_reasons:
            cna_limits[row["sample"]]=row["reason"]
        elif row["assessment"]!="assessable":
            raise ValueError("Unresolved copy-number computation for "+row["sample"])
    limits={}
    for name,branch in by_branch.items():
        states=branch["sample_statuses"]
        if set(states)!=samples:
            raise ValueError("Incomplete per-specimen native branch "+name)
        for sid,state in states.items():
            if name in {"cna","reports"} and sid in cna_limits and state=="not_assessable":
                limits.setdefault(sid,{})[name]=cna_limits[sid]
            elif name=="methylation" and state in {"no_cpg_modifications","no_classifier_probes"}:
                limits.setdefault(sid,{})[name]=state
            elif state!="complete" and not (name=="variants" and state=="not_applicable"):
                raise ValueError(f"Unfinished native analysis for {sid} ({name}, {state})")
    return dict(native_status=outcome, assay_limits=limits, config=evidence,
                manifest=stamp(directory/"native_run_manifest.json"),summary=stamp(directory/"workflow_summary.json"))


class CohortConfigurationError(ValueError):
    pass


def native_command(sheet, image):
    config = PROJECT / "config/run.yml"
    migration = OUT / "runtime_upgrade.json"
    if config.is_file() and migration.is_file():
        evidence = json.loads(migration.read_text())
        if (evidence["image"] != image or evidence["samples"] != stamp(sheet)
                or evidence["project"] != str(PROJECT)
                or evidence["launch"] != stamp(config.with_name("launch.json"))
                or evidence["config"] != stamp(config)):
            raise CohortConfigurationError("The saved cohort or migrated OncoTracer configuration changed")
        for relative, digest in evidence["generated_files"].items():
            if stamp(PROJECT / relative)["sha256"] != digest:
                raise CohortConfigurationError("The saved OncoTracer input table changed: " + relative)
        return [str(CLI), "run", "--config", str(config), "--backend", "docker", "--image", image]
    return [str(CLI), "launch", "--samples", str(sheet), "--project", str(PROJECT), "--cache", str(CACHE),
            "--specimen", "fresh", "--analysis", "full", "--methylation", "--methylation-caller", "modkit",
            "--threads", "32", "--memory", "128GB", "--parallel-samples", "4", "--image", image,
            "--cpu", "--accept-sturgeon-license"]


def main():
    with (OUT/".cohort.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        step="pooled_input_check"
        try:
            if (OUT/"oncotracer_completed.json").is_file():return
            reg=clinical();pool=json.loads((OUT/"pooled_inputs.json").read_text())
            if pool["workbook"]!=stamp(pool["workbook"]["path"]):raise ValueError("Workbook differs from the pooled input receipt")
            results=[]
            # Queue raw-signal selection ahead of the single GPU basecaller.
            ordered=list(SAMPLES)
            with ThreadPoolExecutor(max_workers=2) as executor:
                futures={s:executor.submit(select,s) for s in ordered}
                for sid in ordered:
                    step="selecting_raw_signals";status(step,sample=sid)
                    futures[sid].result()
                    step="super_accuracy_basecalling";status(step,sample=sid)
                    bam,fq=recall(sid)
                    r=reg[sid]
                    results.append(dict(sample=sid,fastq_dir=str(fq.parent),modbam=str(bam),
                                       status=r["status"],tissue="blood" if r["specimen"]=="Peripheral blood" else r["specimen"],
                                       diagnosis=r["diagnosis"],sample_type=r["specimen"],methylation="true"))
            sheet=OUT/"oncotracer_samples.csv";table(sheet,results,",")
            image = release_image()
            cmd = native_command(sheet, image)
            with (OUT/"oncotracer.log").open("a") as log:
                # The paper's saved ONT configuration already records Sturgeon license acknowledgement.
                step="oncotracer_preflight";status(step)
                preview = subprocess.run(cmd + ["--dry-run"], cwd=PAPER, stdout=subprocess.PIPE,
                                         stderr=subprocess.STDOUT, text=True)
                print(preview.stdout, file=log, end="", flush=True)
                if preview.returncode:
                    persistent = ("The generated run.yml was edited", "Generated sample tables changed",
                                  "This project was created with different inputs or options")
                    if any(message in preview.stdout for message in persistent):
                        raise CohortConfigurationError(preview.stdout.strip())
                    preview.check_returncode()
                branches={"cna","variants","methylation","reports"}
                manifest=PROJECT/"results/06_workflow_summary/native_run_manifest.json"
                workflow=None
                previous=manifest.stat().st_mtime_ns if manifest.exists() else None
                if previous is not None:
                    try:
                        workflow=checked_workflow(PROJECT,SAMPLES,branches)
                        verify_native_tables(manifest.with_name("cna_assessment.tsv"),reg)
                    except (OSError,ValueError,KeyError) as error:
                        print("Resuming incomplete OncoTracer results",error,file=log,flush=True)
                        workflow=None
                if workflow is None:
                    step="oncotracer_running";status(step,project=str(PROJECT),command=cmd)
                    result=subprocess.run(cmd,cwd=PAPER,stdout=log,stderr=subprocess.STDOUT)
                    if result.returncode not in (0,2):result.check_returncode()
                    workflow=checked_workflow(PROJECT,SAMPLES,branches,previous)
            report=manifest.with_name("cna_assessment.tsv")
            verify_native_tables(report,reg)
            save(OUT/"oncotracer_completed.json",dict(project=str(PROJECT),command=cmd,samples=stamp(sheet),
                 assessment=stamp(report),callsets=[stamp(OUT/"basecalls"/s/"completed.json") for s in SAMPLES],
                 workflow=workflow,image=image,version=subprocess.check_output([str(CLI),"--version"],text=True).strip()))
            status("oncotracer_complete",project=str(PROJECT))
        except CohortConfigurationError as exc:
            status("configuration_needs_review", stage=step, error=str(exc))
            raise SystemExit(os.EX_CONFIG) from exc
        except BaseException as exc:
            status("failed",stage=step,error=str(exc));raise


if __name__=="__main__":
    main()
