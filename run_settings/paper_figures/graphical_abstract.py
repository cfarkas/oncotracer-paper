"""Render the standalone abstract with the same code as the journal editions."""

from argparse import ArgumentParser
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
import os
import subprocess

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "Graphical_Abstract")
    parser.add_argument("--raster", type=Path, help="Render an existing PDF stem at 300 dpi")
    args = parser.parse_args()
    if args.raster:
        return raster(args.raster)
    spec = spec_from_file_location("oncotracer_abstract", ROOT / "papers/scripts/abstract.py")
    renderer = module_from_spec(spec)
    spec.loader.exec_module(renderer)
    stem = "OncoTracer_graphical_abstract"
    renderer.main(args.output, stem)
    # Use the same PDF rasterizer as the journal proofs to keep type and line weights identical.
    interpreter = os.environ.get(
        "FIGURE_PDF_PYTHON", "LocalDisk66e19dbc80814b23/anaconda3/envs/lazyslide311/bin/python"
    )
    subprocess.run([interpreter, __file__, "--raster", str(args.output / stem)], check=True)


def raster(stem):
    import pymupdf as pdf

    with pdf.open(stem.with_suffix(".pdf")) as doc:
        (page,) = doc
        width, height = page.rect.width, page.rect.height
        w, h = [round(v * 300 / 72) for v in (width, height)]
        # Stay inside the last pixel so PDF bounds do not round to an extra row or column.
        pix = page.get_pixmap(matrix=pdf.Matrix((w - 0.02) / width, (h - 0.02) / height), alpha=False)
        assert (pix.width, pix.height) == (w, h)
        pix.set_dpi(300, 300)
        pix.save(stem.with_suffix(".png"))


if __name__ == "__main__":
    main()
