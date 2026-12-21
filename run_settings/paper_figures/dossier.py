"""Assemble the paper's verified main figures, individual panels and concise legends for email."""
import argparse
from datetime import datetime
import fcntl
import hashlib
import json
from pathlib import Path
import publication_figures as platesrc
import tempfile
import zipfile
from zoneinfo import ZoneInfo

PAPER = Path(__file__).resolve().parents[2]
OUT = PAPER / "dossiers"
FIGURES = tuple([f"Fig{i}" for i in platesrc.MAIN] + [f"Supp{i}" for i in range(1, 8)])
STATE = PAPER / "run_settings/ont_nov2026_pool/state"
RELEASE = PAPER / "run_settings/v6_3_1_release"
TZ = ZoneInfo("America/Santiago")


def read(path):
    return json.loads(path.read_text())


def digest(path, algorithm="sha256"):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream,algorithm).hexdigest()


def complete():
    release = read(RELEASE/"state.json")
    if release.get("status")!="published_and_verified" or not (RELEASE/"published_v6/verification.json").exists():
        raise ValueError("The GitHub and Docker Hub release verification is pending")
    paper = read(STATE/"paper_complete.json")
    pooled_run_figures = ("Fig1", "Fig2", "Fig3", "Fig4", "Supp3", "Supp4")
    expected = {PAPER/f/((("Figure_" if f.startswith("Fig") else "Supplementary_Figure_")+f[-1])+".pdf") for f in pooled_run_figures}
    if (set(Path(i["path"]) for i in paper["figures"])!=expected or len(paper["samples"])!=8
            or len(paper["routes"])!=8 or len(paper["subpanels"])!=len(expected)):
        raise ValueError("The complete eight-library paper receipt is missing")
    for item in [*paper["figures"],*paper["subpanels"],*paper["native"],paper["clinical"],paper["refit"]]:
        if digest(Path(item["path"]))!=item["sha256"]:
            raise ValueError("Updated paper evidence has changed: "+Path(item["path"]).name)


def publication_root():
    """Follow the manuscript actually in use. The original analysis keeps its own plates."""
    checks = PAPER / "papers/analysis/package_checks.json"
    if checks.is_file():
        key = "OncoTracer_Bioinformatics.pdf"
        if read(checks)["files"][key] == digest(PAPER / key):
            return PAPER / "papers/edition"
    return PAPER


def use_reviewed_artwork(items):
    """Replace the checked originals with their corresponding checked review exports."""
    edition = publication_root()
    if edition == PAPER:
        return
    status = read(edition.parent / "analysis/verification.json")
    approved = status["artwork_sha256"]
    # The enlarged junction views are additional source pages, separate from the overview.
    expected = {member for member in items if not member.startswith("Supp1/pages/")}
    if expected != set(approved):
        raise ValueError("Reviewed and original figure file lists differ")
    for member, sha in approved.items():
        source = edition / member
        if source.is_symlink() or digest(source) != sha:
            raise ValueError("Reviewed artwork changed after verification: " + member)
        items[member] = (source, sha)


def collect():
    items,counts,bindings = {},{},{}
    def add(source, member, expected=None):
        if (member in items or source.is_symlink() or not source.is_file() or source.stat().st_size==0
                or source.suffix not in {".pdf",".png",".svg",".txt"} or ".." in Path(member).parts):
            raise ValueError("Invalid figure deliverable: "+member)
        measured = digest(source)
        if expected and measured!=expected:
            raise ValueError("Changed export: "+member)
        items[member] = (source,measured)
    for folder in FIGURES:
        base = platesrc.folder(folder)
        binding = base/"provenance/subpanels.json"
        data = read(binding)
        bindings[folder]=digest(binding)
        stem = ("Figure_" if folder.startswith("Fig") else "Supplementary_Figure_")+folder[-1]
        if (data["figure"]!=folder or data["source"]!=stem+".pdf" or data["legend"]!=stem+"_legend.txt"
                or data["dpi"]<300):
            raise ValueError("Unexpected manuscript figure: "+folder)
        add(base/data["source"],folder+"/"+data["source"],data["source_sha256"])
        add(base/data["legend"],folder+"/"+data["legend"],data["legend_sha256"])
        if folder == "Fig7":
            add(base/"Figure_7_detailed_legend.txt", "Fig7/Figure_7_detailed_legend.txt")
        if folder=="Supp1":
            atlas = read(base/"strong_fusions/figure_manifest.json")
            if atlas["atlas_pages"]!=data["pages"]:
                raise ValueError("Supplementary Figure 1 page count has changed")
            add(base/(stem+".png"),folder+"/"+stem+".png",atlas["outputs"][stem+".png"]["sha256"])
            for page in atlas["pages"]:
                name=page["stem"]
                if Path(name).name!=name:
                    raise ValueError("Invalid atlas page name")
                for ext in (".pdf",".png",".svg"):
                    add(base/"strong_fusions/pages"/(name+ext),folder+"/pages/"+name+ext)
        else:
            for ext in (".png",".svg"):
                add(base/(stem+ext),folder+"/"+stem+ext)
        expected = {p["stem"]+ext for p in data["panels"] for ext in (".pdf",".png")}
        if not expected or set(data["files"])!=expected or len(expected)!=2*len(data["panels"]):
            raise ValueError("Panel manifest incomplete: "+folder)
        for name,sha in data["files"].items():
            if Path(name).name!=name or not name.startswith(stem+"_"):
                raise ValueError("Unexpected panel filename")
            add(base/"subpanels"/name,folder+"/subpanels/"+name,sha)
        counts[folder]=len(data["panels"])
    for suffix in (".pdf", ".png", ".svg", "_legend.txt"):
        relative = "Graphical_Abstract/OncoTracer_graphical_abstract" + suffix
        add(PAPER / relative, relative)
    use_reviewed_artwork(items)
    return items,counts,bindings


def build(kind,date,revision=1):
    OUT.mkdir(exist_ok=True)
    if revision<1: raise ValueError("The dossier revision must be a positive integer")
    stem = "OncoTracer_paper_figures" if kind == "current" else "OncoTracer_paper_figures_"+kind+"_"+date
    if revision>1:
        stem += f"_rev{revision}"
    archive,receipt = OUT/(stem+".zip"),OUT/(stem+".json")
    with (OUT/".dossier.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        if kind=="final":
            complete()
        if kind == "current":
            for folder in FIGURES:
                receipt_path = PAPER / "run_settings/paper_code_review" / (folder + ".json")
                for path, expected in read(receipt_path)["files"].items():
                    if digest(PAPER / path) != expected:
                        raise ValueError("Figure differs from its publication receipt: " + path)
        items,counts,bindings = collect()
        if receipt.exists() and archive.exists():
            old = read(receipt)
            if ((old.get("index_figures")==len(counts) and old["binding_sha256"]==bindings and all(old["member_sha256"].get(k)==v[1] for k,v in items.items()))
                    or (OUT/(stem+"_sent.json")).exists()):
                if digest(archive)!=old["sha256"]:
                    raise ValueError("Dossier differs from its signed-off contents")
                return receipt
        now = datetime.now(TZ)
        with tempfile.TemporaryDirectory(dir=OUT) as tmp:
            staging = Path(tmp)/archive.name
            index = [("OncoTracer paper figures | "+("Interim snapshot" if kind=="interim" else "Current figures" if kind=="current" else "Final dossier")),
                     now.strftime("%d %B %Y, %H:%M %Z (Santiago)"), "",
                     "Graphical abstract, Figures 1–8 and Supplementary Figures 1–7",
                     "Each folder contains the complete figure, its manuscript legend and standalone PDF and PNG files for each labeled panel.",
                     "Supplementary Figure 1 also includes the individual rearrangements at larger scale.", ""]
            if kind=="interim" and not (STATE/"paper_complete.json").is_file():
                index.extend(["The eight November libraries are still being incorporated. The figures represent the validated exports available at this snapshot.", ""])
            index.extend(f"{folder}    {n} labeled panels" for folder,n in counts.items())
            with zipfile.ZipFile(staging,"w",compression=zipfile.ZIP_DEFLATED,compresslevel=5) as z:
                z.writestr("Index.txt","\n".join(index)+"\n")
                for member,(src,sha) in sorted(items.items()):
                    z.write(src,member)
            with zipfile.ZipFile(staging) as z:
                if z.testzip() or set(z.namelist())!={*items,"Index.txt"}:
                    raise ValueError("ZIP integrity failure")
                for member,(src,sha) in items.items():
                    with z.open(member) as stream:
                        if hashlib.file_digest(stream,"sha256").hexdigest()!=sha:
                            raise ValueError("A figure changed while staging: "+member)
            if any(digest(platesrc.folder(f)/"provenance/subpanels.json")!=h for f,h in bindings.items()):
                raise ValueError("Manuscript panel exports changed during snapshot")
            meta = dict(kind=kind,index_figures=len(counts),created=now.isoformat(),path=str(archive),bytes=staging.stat().st_size,
                        md5=digest(staging,"md5"),sha256=digest(staging),figures=len(counts),
                        panels=sum(counts.values()),counts=counts,members=len(items)+1,binding_sha256=bindings,
                        member_sha256={k:v[1] for k,v in items.items()})
            staging.replace(archive)
            tmpmeta = Path(tmp)/receipt.name
            tmpmeta.write_text(json.dumps(meta,indent=2)+"\n");tmpmeta.replace(receipt)
        return receipt


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kind",choices=("current","interim","final"))
    parser.add_argument("--date",type=lambda s:datetime.strptime(s,"%Y-%m-%d").date().isoformat())
    parser.add_argument("--revision",type=int,default=1,help="Use a distinct edition for revised figures issued on the same date")
    args=parser.parse_args()
    print(build(args.kind,args.date or datetime.now(TZ).date().isoformat(),args.revision),flush=True)
