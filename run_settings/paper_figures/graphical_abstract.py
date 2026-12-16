"""Render the standalone abstract with the same code as the journal editions."""

from argparse import ArgumentParser
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "Graphical_Abstract")
    args = parser.parse_args()
    spec = spec_from_file_location("oncotracer_abstract", ROOT / "papers/scripts/abstract.py")
    renderer = module_from_spec(spec)
    spec.loader.exec_module(renderer)
    renderer.main(args.output, "OncoTracer_graphical_abstract", include_png=True)


if __name__ == "__main__":
    main()
