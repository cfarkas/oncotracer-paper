"""Regenerate manuscripts' figure files from the retained evidence, then verify and fingerprint the outputs."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import time

PAPER=Path(__file__).resolve().parents[2]
PY=str(PAPER/"Fig4/env/bin/python")
OUT=PAPER/"run_settings/paper_code_review"
COMMANDS={
 "Fig7":[["env","FIG7_OUTPUT=Fig7/updates/complete","bash","Fig7/make_figure7.sh"]],
 "Fig8":[["bash","Fig8/make_figure8.sh"]],
 "Supp7":[["bash","Supp7/make_supp7.sh"]],
 "Fig1":[["bash","Fig1/06_make_figure1.sh"],["bash","Fig1/07_validate_figure1.sh"]],
 "Fig2":[["bash","Fig2/make_figure2.sh"]],
 "Fig3":[["bash","Fig3/make_figure3.sh","--render-only"]],
 "Fig4":[["bash","Fig4/07_validate_figure4.sh","--science-only"],[PY,"Fig4/scripts/06_render.py"],
         [PY,"run_settings/paper_figures/supplementary_tables.py"],[PY,"Fig4/scripts/07_validate.py"]],
 "Supp6":[["bash","Supp6/make_supp6.sh"]],
 "Fig5":[["bash","Fig5/make_figure5.sh"]],
 "Supp1":[["bash","Supp1/make_supp1.sh","--plot-only"]],
 "Supp2":[["bash","Supp2/make_supp2.sh"]],
 "Supp3":[[PY,"Supp3/scripts/06_render.py"],[PY,"Supp3/scripts/07_validate.py"]],
 "Supp4":[[PY,"Supp3/scripts/06_render.py","--supp4-only"],[PY,"Supp3/scripts/07_validate.py"]],
 "Supp5":[["bash","Supp5/make_supp5.sh"]],
 "Fig6":[["bash","Fig6/make_figure6.sh"]]}


def digest(p):
    with p.open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()


def inspect(folder,start):
    d=PAPER/('Fig7/updates/complete' if folder=='Fig7' else folder)
    n=''.join(c for c in folder if c.isdigit())
    stem=("Supplementary_Figure_" if folder.startswith("Supp") else "Figure_")+n
    files=[d/(stem+ext) for ext in [".pdf",".png","_legend.txt"]]
    panels=sorted((d/"subpanels").glob("*.pdf"))
    if not panels:raise ValueError("Missing subpanels for "+folder)
    if any(not p.with_suffix(".png").is_file() for p in panels):raise ValueError("Missing PNG subpanel")
    info=subprocess.check_output(["pdfinfo",str(files[0])],text=True)
    if not any(line.split()==["Pages:","1"] for line in info.splitlines()):raise ValueError("Expected a one-page publication figure")
    if files[0].stat().st_mtime < start-2:raise ValueError("Figure was not regenerated: "+folder)
    return {"files":{str(p.relative_to(PAPER)):digest(p) for p in files},"subpanels":len(panels)}


def refresh_legends(names):
    """Preserve original render times while recording independently checked legend changes."""
    subprocess.run(["bash","run_settings/paper_figures/export.sh","--legends-only",*names], cwd=PAPER, check=True)
    for name in names:
        path = OUT/(name+".json")
        record = json.loads(path.read_text())
        for rel, value in record["files"].items():
            if rel.endswith("_legend.txt"):
                record["files"][rel] = digest(PAPER/rel)
            elif digest(PAPER/rel) != value:
                raise ValueError(f"Artwork changed for {name}. Rebuild the figure.")
        record["legend_updated"] = time.time()
        path.write_text(json.dumps(record, indent=2)+"\n")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("figures",nargs="*",metavar="FIGURE")
    parser.add_argument("--render-only",action="store_true",help="Reuse the retained S2 and Figure 2 evidence")
    parser.add_argument("--legends-only", action="store_true",help="Refresh legends on verified, unchanged artwork")
    args=parser.parse_args();names=args.figures or list(COMMANDS)
    if args.render_only:
        for name in ("Supp2","Fig2"):
            COMMANDS[name][0].append("--render-only")
    if set(names)-COMMANDS.keys():parser.error("Unknown figure: "+", ".join(sorted(set(names)-COMMANDS.keys())))
    if args.legends_only:
        static = set(names) & {"Fig7","Fig8","Supp7"}
        # The pooled and profile plates each have a separately maintained caption.
        if set(names)-static:
            refresh_legends([name for name in names if name not in static])
        for name in static:
            folder=PAPER/("Fig7/updates/complete" if name=="Fig7" else name)
            caption,=folder.glob("*_legend.txt")
            if not caption.read_text().strip():raise ValueError(caption)
        return
    # Supp3 writes Supp4 in the same render; its validation also pins the scientific inputs used by Fig4.
    if "Supp3" in names and "Supp4" in names:
        COMMANDS["Supp4"]=[]
    elif "Supp3" in names and args.render_only:
        # Style edits to the workflow leave the published detection figure unchanged.
        COMMANDS["Supp3"][0].append("--supp3-only")
    elif "Supp4" in names:
        # This path checks S3 pixel for pixel without republishing its files.
        assert "--supp4-only" in COMMANDS["Supp4"][0]
    ordering=["Fig1","Fig2","Fig3","Supp1","Supp2","Supp3","Supp4","Fig4","Supp5","Supp6","Fig5","Fig6","Fig7","Fig8","Supp7"]
    names=[name for name in ordering if name in names]
    OUT.mkdir(exist_ok=True);(OUT/"logs").mkdir(exist_ok=True)
    start_supp=None
    for name in names:
        start=time.time()
        if name=="Supp3":start_supp=start
        with (OUT/"logs"/(name+".log")).open("w") as log:
            for command in COMMANDS[name]:
                print(name,command[-1],flush=True)
                subprocess.run(command,cwd=PAPER,stdout=log,stderr=subprocess.STDOUT,check=True)
        record=inspect(name,start_supp if name=="Supp4" and start_supp else start)
        record.update(commands=COMMANDS[name],started=start,completed=time.time())
        receipt = OUT/("logs" if name in {"Fig7","Fig8","Supp7"} else ".")/(name+".json")
        receipt.write_text(json.dumps(record,indent=2)+"\n")
        print(name,"verified",flush=True)
    if names:
        # Assemble the twelve figure tables only after rendering the selected panels.
        tables=[PY,"run_settings/paper_figures/supplementary_tables.py"]
        subprocess.run(tables,cwd=PAPER,check=True)
        subprocess.run([*tables,"--check"],cwd=PAPER,check=True)
        subprocess.run([PY, "run_settings/paper_figures/validate_platform.py"], cwd=PAPER, check=True)


if __name__=="__main__":main()
