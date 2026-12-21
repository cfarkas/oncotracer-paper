"""Refresh the reading copies in papers/edition from the verified journal packages."""

import hashlib
import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[2]
EDITION = ROOT / "papers/edition"


def digest(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def main():
    if not EDITION.is_dir():
        return
    receipt = json.loads((ROOT / "run_settings/paper_code_review/journal_packages.json").read_text())
    files = receipt["working_files"].copy()
    for journal in ("Bioinformatics", "Genome_Biology", "Genome_Research"):
        files[f"dossiers/OncoTracer_{journal}_review.pdf"] = receipt[journal.lower()]["sha256"]
    for ext in ("pdf", "docx"):
        name = f"OncoTracer_Bioinformatics.{ext}"
        files[name] = files[f"Bioinformatics/{name}"]
    files["dossiers/OncoTracer_supplementary_figures.pdf"] = files["Bioinformatics/Supplementary_Figures.pdf"]
    for path in [ROOT / "dossiers/OncoTracer_Supplementary_Tables.xlsx",
                 ROOT / "Supplementary_Tables/Contents.txt", *(ROOT / "Supplementary_Tables").glob("Supp_Table*.csv")]:
        files[str(path.relative_to(ROOT))] = digest(path)

    # Stage all changes before replacing any copies. Preserve the original comparison artwork.
    with TemporaryDirectory(dir=EDITION) as temp:
        updates = []
        for name, expected in files.items():
            source, dest = ROOT / name, EDITION / name
            if not dest.resolve().is_relative_to(EDITION) or source.is_symlink() or dest.is_symlink():
                raise ValueError(f"Unexpected path for {name}")
            if digest(source) != expected:
                raise ValueError(f"Journal file changed after verification: {name}")
            if dest.is_file() and digest(dest) == expected:
                continue
            stage = Path(temp) / name
            stage.parent.mkdir(exist_ok=True, parents=True)
            shutil.copy2(source, stage)
            if digest(stage) != expected:
                raise ValueError(f"Copy failed verification for {name}")
            updates.append((stage, dest))
        for stage, dest in updates:
            dest.parent.mkdir(exist_ok=True, parents=True)
            stage.replace(dest)
    print(f"Checked {len(files)} journal files in papers/edition and refreshed {len(updates)}.")


if __name__ == "__main__":
    main()
