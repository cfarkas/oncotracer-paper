"""Inventory first-party paper programs, check their syntax and document each figure entry point."""
import argparse
import ast
import collections
import csv
import hashlib
import json
import os
import shutil
from pathlib import Path
import subprocess
import tempfile

PAPER=Path(__file__).resolve().parents[2]
OUTPUT=PAPER/"run_settings/paper_code_review"
LANG={".py":"Python",".sh":"Shell",".bash":"Shell",".R":"R",".r":"R",".ipynb":"Notebook",".nf":"Nextflow",".pl":"Perl",".cpp":"C++",".awk":"awk"}
EXTERNAL={"env",".venv","venv","site-packages","dist-packages","raw_data","oncotracer_outputs","oncotracer_v6_3","oncotracer_v7",
          "pod5_env","conda-meta","node_modules",".git","__pycache__","tools","cache","inputs","references",
          "work","vendor","third_party","pkgs",".nextflow","share","lib64","conda","software","dist","artifacts","cleanup_records"}
SKIP_PREFIX=("dorado-runtime","dorado_runtime","pytorch-","ont-fast5","patched_neuro","oncotracer-v","oncotracer_v","native-v","htslib-")
ARCHIVED = {"archive", "history", "historial", "baseline", "cleanup_records", "retired",
            "resource_usage", "v5_scheduler_20261119", "provenance", "presentation_snapshots",
            "baseline_code", "classifiers", "autoencoder_nnls_runs", "caller_versions", "edition"}
SCIENCE={
 "Fig8":"Cell composition and leukemia subtype methylation at factor sites.",
 "Supp7":"Methylation and chromatin domain comparisons.",
 "Fig7":"Same-read CpG blocks, transcription factor profiles and external coverage checks.",
 "papers":"Journal builds and figure rendering.",
 "Fig1":"Library-level copy number, depth, classifier eligibility and tissue identity.",
 "Fig2":"Direct tumor-only variant support, imputation and paired platform comparisons.",
 "Fig3":"Image features, clinical associations and variant evidence by lymphoma case.",
 "Fig4":"Measured methylation, source marker panels, held-out deconvolution and clinical blood contrasts.",
 "Supp6":"Sequencing depth, native CpG profiles and recovery of cell fractions.",
 "Fig6":"Promoter and CTCF co-methylation, classifier masks, culture phenotypes and per-nucleus fluorescence.",
 "Fig5":"CpG modification at motifs, estimated B-cell DNA and clinical blast percentages.",
 "Supp1":"DNA breakpoint molecules and coding-frame context for candidate rearrangements.",
 "Supp2":"Panel visibility, read-level coverage and ClinVar evidence.",
 "Supp3":"Donor separation, learning curves and the Figure 4 model-selection policy.",
 "Supp4":"Cell-type detection, pooled and type-balanced metrics on known mixtures.",
 "Supp5":"Single-layer and matched-depth comparisons in held-out donors.",
 "run_settings":"Reproduction, reference preparation, cohort management and publication outputs.",
 "resource_usage":"Historical runtime and resource evidence.",
 "analyses":"Pinned computational inputs and run evidence used by the paper.",
 "metadata":"Coded sample traceability and the hospital request."}


def sources():
    for folder in SCIENCE:
        base=PAPER/folder
        if folder=="papers":
            base=base/"scripts"
        for root,dirs,files in os.walk(base,followlinks=False):
            dirs[:]=sorted(d for d in dirs if d not in EXTERNAL and not d.startswith(SKIP_PREFIX))
            for name in sorted(files):
                p=Path(root)/name
                if not p.is_symlink() and p.suffix in LANG:yield p
    for p in (PAPER/"papers").glob("*.sh"):
        if not p.is_symlink():yield p
    for p in PAPER.iterdir():
        if p.is_file() and not p.is_symlink() and p.suffix in LANG:yield p


def main():
    OUTPUT.mkdir(exist_ok=True);items=[];rfiles=[];workflow_checks={}
    for p in sources():
        rel=p.relative_to(PAPER);language=LANG[p.suffix]
        blob=p.read_bytes();s=blob.decode("utf8",errors="replace")
        scope=rel.parts[0]
        role=("archived evidence" if ARCHIVED.intersection(rel.parts)
              else "test or validation" if "test" in p.stem or "validat" in p.stem or "tests" in rel.parts
              else "entry point" if scope=="analyses" and p.name=="run.sh"
              else "paper program" if scope=="analyses" and "scripts" in rel.parts
              else "historical run provenance" if scope in ("resource_usage","analyses")
              else "entry point" if p.name.startswith(("make_","reproduce_"))
              else "paper program")
        status="inventoried"; description=""
        functions=[]
        if language=="Python":
            try:
                tree=ast.parse(blob,filename=str(rel));compile(tree,str(rel),"exec");status="parsed"
                description=(ast.get_docstring(tree) or "").split("\n")[0]
                functions=[n.name for n in tree.body if isinstance(n,(ast.FunctionDef,ast.AsyncFunctionDef,ast.ClassDef))]
            except (SyntaxError,ValueError) as e:status="syntax issue at line "+str(getattr(e,"lineno","?"))
        elif language=="Shell":
            chk=subprocess.run(["bash","-n",str(p)],capture_output=True)
            status="parsed" if chk.returncode==0 else "shell syntax issue"
        elif language=="C++":
            prefix=Path(shutil.which("samtools")).resolve().parents[1]
            run=subprocess.run(["c++","-std=c++17","-fsyntax-only","-I"+str(prefix/"include"),str(p)],capture_output=True)
            status="C++ syntax verified" if run.returncode==0 else "C++ syntax issue"
        elif language=="Nextflow":
            signature=hashlib.sha256(blob).hexdigest()
            if signature not in workflow_checks:
                with tempfile.TemporaryDirectory(prefix="paper-nf-preview-") as work:
                    target=Path(work)/"main.nf"
                    shutil.copyfile(p,target)
                    check=subprocess.run(["nextflow","run","main.nf","-preview","-offline"],cwd=work,capture_output=True)
                workflow_checks[signature]=check.returncode==0
            status="offline Nextflow preview" if workflow_checks[signature] else "Nextflow preview issue"
        elif language=="R":rfiles.append(p)
        elif language=="Notebook":
            try:
                obj=json.loads(s);assert "cells" in obj;status="valid notebook structure"
            except (ValueError,AssertionError):status="invalid notebook"
        items.append(dict(path=str(rel),language=language,role=role,review=status,sha256=hashlib.sha256(blob).hexdigest(),
                          unit=SCIENCE.get(scope,"Paper entry point or presentation"),description=description[:190],top_level_symbols=",".join(functions)))
    if rfiles:
        with tempfile.NamedTemporaryFile(mode="w") as f:
            for p in rfiles:f.write(str(p)+"\n")
            f.flush()
            code="v<-readLines(commandArgs(TRUE)[1]);for(p in v) cat(if(tryCatch({parse(p);TRUE},error=function(e)FALSE)) 'parsed' else 'R syntax issue','\\n',sep='')"
            r=subprocess.run(["/usr/bin/Rscript","--vanilla","-e",code,f.name],text=True,capture_output=True,check=True)
        results=dict(zip((str(p.relative_to(PAPER)) for p in rfiles),r.stdout.splitlines(),strict=True))
        for row in items:
            if row["path"] in results:row["review"]=results[row["path"]]
    items.sort(key=lambda r:r["path"])
    with (OUTPUT/"paper_scripts.tsv").open("w") as f:
        w=csv.DictWriter(f,fieldnames=items[0],delimiter="\t");w.writeheader();w.writerows(items)
    summary=dict(collections.Counter(x["review"] for x in items))
    print(len(items),"paper-area programs",summary)
    if any("issue" in key or "invalid" in key for key in summary):raise SystemExit("Source syntax requires review")


if __name__=="__main__":main()
