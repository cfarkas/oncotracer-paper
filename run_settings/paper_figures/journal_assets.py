"""Build the three journals' local review packages from the same validated artwork and data."""

from hashlib import sha256
from pathlib import Path
import publication_figures as platesrc
import shutil
import subprocess
from zipfile import ZipFile, ZIP_DEFLATED

PAPER = Path(__file__).resolve().parents[2]
NAR = PAPER / "dossiers/previous_targets/NAR"
GR = PAPER / "Genome_Research"
GB = PAPER / "Genome_Biology"
BIO = PAPER / "Bioinformatics"
TABLES = PAPER / "Supplementary_Tables"
SUPPLEMENT = PAPER / "dossiers/OncoTracer_supplementary_figures.pdf"

WORKBOOK = PAPER / "dossiers/OncoTracer_Supplementary_Tables.xlsx"


def table(number):
    return TABLES / f"Supp_Table{number}.csv"


def file_digest(path):
    with path.open("rb") as stream:
        digest = sha256()
        for block in iter(lambda: stream.read(2**20), b""):
            digest.update(block)
    return digest.digest()


def archive(path, files, check_size=True):
    with ZipFile(path, "w", ZIP_DEFLATED, compresslevel=7) as writer:
        for f in files:
            writer.write(f, f.name)
    with ZipFile(path) as z:
        assert z.namelist() == [f.name for f in files]
        for f in files:
            assert sha256(z.read(f.name)).digest() == file_digest(f)
    if check_size:
        assert path.stat().st_size < 20_000_000, path.name
    print(path.name, f"{path.stat().st_size / 1e6:.2f} MB")


def tables():
    full = [TABLES / "Contents.txt", WORKBOOK, *platesrc.BOOKS, *[table(i) for i in range(1,13)]]
    archive(GR / "Supplemental_Tables.zip", full)
    archive(GB / "Additional file 2.zip", full)
    shutil.copyfile(GB / "Additional file 2.zip", BIO / "Supplementary_Tables.zip")


def figures():
    for folder in (GB, GR, BIO):
        (folder / "Figures").mkdir(parents=True, exist_ok=True)
    shutil.copyfile(SUPPLEMENT, GB / "Additional file 1.pdf")
    shutil.copyfile(SUPPLEMENT, BIO / "Supplementary_Figures.pdf")
    for ext in ("docx", "pdf"):
        manuscript = PAPER / f"OncoTracer_Bioinformatics.{ext}"
        shutil.copyfile(manuscript, BIO / manuscript.name)
    assert (GB / "Additional file 1.pdf").stat().st_size < 20_000_000
    for i in platesrc.MAIN:
        source = platesrc.artwork(i)
        shutil.copyfile(source, GR / "Figures" / source.name)
        shutil.copyfile(source, BIO / "Figures" / source.name)
        target = GB / "Figures" / source.name
        if source.stat().st_size < 10_000_000:
            shutil.copyfile(source, target)
            continue
        # Keep text and strokes as vectors. Reduce only the embedded histology rasters.
        subprocess.run(
            [
                "gs",
                "-q",
                "-dSAFER",
                "-dBATCH",
                "-dNOPAUSE",
                "-sDEVICE=pdfwrite",
                "-dCompatibilityLevel=1.6",
                "-dEmbedAllFonts=true",
                "-dSubsetFonts=true",
                "-dAutoRotatePages=/None",
                "-dDownsampleColorImages=true",
                "-dColorImageDownsampleType=/Bicubic",
                "-dColorImageResolution=300",
                "-dColorImageDownsampleThreshold=1",
                "-dAutoFilterColorImages=false",
                "-dColorImageFilter=/DCTEncode",
                "-dJPEGQ=92",
                f"-sOutputFile={target}",
                source,
            ],
            check=True,
        )
        assert target.stat().st_size < 10_000_000


if __name__ == "__main__":
    figures()
    tables()
