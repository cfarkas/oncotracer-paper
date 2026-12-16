"""Publish all three exports from one model decision and restore the prior build on failure."""
import argparse
import fcntl
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
FIG = HERE.parents[1]
PAPER = FIG.parent
sys.path.insert(0, str(FIG/"blood_strategies/scripts"))
import core

PDFS = [FIG/"Figure_4.pdf", PAPER/"Supp3/Supplementary_Figure_3.pdf",
        PAPER/"Supp4/Supplementary_Figure_4.pdf"]


def outputs():
    """Only generated files from the steps below, including validation receipts."""
    patterns = ("Fig4/Figure_4.*", "Fig4/index.html", "Fig4/Supplementary_Table_Figure_4*.csv", "Fig4/legends/*",
                "Fig4/source_data/*.tsv", "Fig4/source_data/blood_model_update/*", "Fig4/provenance/*.json",
                "Fig4/read_attention/source_data/*", "Fig4/cns_fine/source_data/*", "Fig4/cns_fine/validation.json",
                "Supp3/Supplementary_*", "Supp3/index.html", "Supp3/legends/*", "Supp3/source_data/*.tsv",
                "Supp3/provenance/*.json", "Supp4/Supplementary_*", "Supp4/legends/*", "Supp4/source_data/*",
                "analyses/EB50_peripheral_blood_monocyte_comparison.pdf", "analyses/peripheral_blood_all_cell_types.pdf",
                "Fig4/blood_strategies/post_download_refit/selection.json","run_settings/ont_nov2026_pool/state/blood_application/*")
    patterns += tuple(f"{name}/subpanels/{suffix}" for name in ("Fig4","Supp3","Supp4") for suffix in ("*.pdf","*.png"))
    patterns += ("Fig4/Figure_4_legend.txt","Supp4/provenance/subpanels.json","Supp4/index.html")
    return sorted({p for pattern in patterns for p in PAPER.glob(pattern) if p.is_file()})


def run_command(command):
    print("Running", " ".join(map(str, command)), flush=True)
    subprocess.run(list(map(str, command)), cwd=PAPER, check=True)


def verify_pdfs():
    records = []
    for f in PDFS:
        dimensions = subprocess.check_output(["pdfinfo", str(f)], text=True)
        if not re.search(r"^Pages:\s+1\s*$", dimensions, re.M):
            raise ValueError("Unexpected PDF page count in " + str(f))
        records.append(core.stamp(f))
    return records


def restore(saved):
    files = [p for p in saved.rglob("*") if p.is_file()]
    prior = {PAPER/p.relative_to(saved) for p in files}
    for current in set(outputs()) - prior:
        current.unlink()
    for file in files:
        current = PAPER/file.relative_to(saved)
        temporary = current.with_suffix(current.suffix + ".restore")
        shutil.copy2(file, temporary)
        temporary.replace(current)


def publish(run,render_only=False,figure4_only=False):
    clinical_state=PAPER/"run_settings/ont_nov2026_pool/state"
    if (clinical_state/"pooled_inputs.json").is_file():
        while not (clinical_state/"fig1_updated.json").is_file():
            core.write_json(HERE/"status.json",dict(stage="refit_complete_waiting_for_clinical_inputs",
                            checked_at=core.now(), decision=str(run/"candidate_decision.json")))
            time.sleep(45)
    candidate = core.load_json(run/"candidate_decision.json")
    for item in candidate["replacements"].values():
        core.verify(item)
    for part in ("outer_fold1","outer_fold2","outer_fold3","final"):
        for item in core.load_json(run/"models"/part/"evaluated.json")["outputs"]:
            core.verify(item)
    previous = run/"publication_recovery"
    with (FIG/".make_figure4.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        # A previous worker could have lost power between writing the new tables and verifying them.
        if (previous/"ready").exists():
            restore(previous/"files")
        else:
            saved = previous/"files"
            saved.mkdir(parents=True, exist_ok=True)
            for current in outputs():
                target = saved/current.relative_to(PAPER)
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(current, target)
            (previous/"ready").write_text("recoverable\n")
        try:
            core.write_json(HERE/"selection.json", candidate)
            stages = [[sys.executable, FIG/"scripts/06_render.py"]]
            if not figure4_only:
                stages.append([sys.executable, PAPER/"Supp3/scripts/06_render.py"])
            stages.append(["bash", FIG/"07_validate_figure4.sh"])
            if not (render_only or figure4_only):
                preparation = [[sys.executable, FIG/"cns_fine/analyze.py", "--refit"],
                               [sys.executable, FIG/"read_attention/score.py"],
                               [sys.executable, FIG/"scripts/05_prepare_blood_update.py"]]
                if (clinical_state/"clinical_sources.json").is_file():
                    preparation.insert(0,[sys.executable,clinical_state.parent/"predict_blood.py"])
                stages = preparation + stages
            for command in stages:
                run_command(command)
            checked = [FIG/"provenance/validation.json", PAPER/"Supp3/provenance/validation.json"]
            if any(core.load_json(p)["status"] != "passed" for p in checked):
                raise ValueError("Figure validation receipt did not pass")
            publication = core.load_json(FIG/"provenance/paper_methylation_update.json")
            if not {"Fig4","Supp3","Supp4"}.issubset(publication["refreshed_figures"]):
                raise ValueError("The publication record omits a requested figure")
            decision = core.load_json(FIG/"read_attention/source_data/decision.json")
            core.write_json(run/"publication_complete.json", dict(completed_at=core.now(), figures=verify_pdfs(),
                            fitting=core.stamp(run/"candidate_decision.json"), blood=decision["blood"], CNS=decision["CNS"],
                            selected_refit=candidate["adopted"], validations=[core.stamp(p) for p in checked],
                            paper_update=core.stamp(FIG/"provenance/paper_methylation_update.json")))
        except BaseException:
            restore(previous/"files")
            raise
        # The complete scientific source and the existing recovery archive preserve previous numerical results.
        shutil.rmtree(previous)


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run",type=Path)
    mode=parser.add_mutually_exclusive_group()
    mode.add_argument("--render-only",action="store_true",help="Render and validate the figures using the existing verified model fits and clinical predictions.")
    mode.add_argument("--figure4-only",action="store_true",help="Redraw only Figure 4 from the verified fits, then validate the full publication set.")
    args=parser.parse_args()
    publish(args.run.resolve(),args.render_only,args.figure4_only)
