"""Populate the launch cache from existing verified public assets before patient analysis."""
import subprocess
from types import SimpleNamespace
from pathlib import Path
from oncotracer_cli.managed_resources import prepare_for_launch
from paper_cohort import release_image

PAPER = Path(__file__).resolve().parents[2]
CACHE = PAPER/"oncotracer_outputs/nov2026_reference_cache"


def seed(src, dest, *filters):
    dest.mkdir(parents=True, exist_ok=True)
    subprocess.run(["rsync","-a",*filters,"--exclude=*.lock","--exclude=*.partial","--exclude=*.part",
                    str(src)+"/",str(dest)+"/"],check=True)


def seed_reference(src, dest):
    # The shared genome needs persistent reader locks. The runtime's separate
    # annotation cache records absolute ownership and must be created locally.
    seed(src, dest, "--exclude=/.oncotracer/reference-cache/")
    relative = Path("references/samurai_hg38/.oncotracer/locks")
    names = ("samurai-hg38-map-ont.minimap2-index.lock", "samurai-hg38.bwa-index.lock")
    sources = [src / relative / name for name in names]
    for path in sources:
        if path.is_symlink() or not path.is_file() or path.stat().st_size:
            raise ValueError(f"Invalid shared-reference reader lock {path}")
    target = dest / relative
    target.mkdir(parents=True, exist_ok=True)
    subprocess.run(["rsync", "-a", "--ignore-existing", *map(str, sources), str(target) + "/"], check=True)
    for name in names:
        path = target / name
        if path.is_symlink() or not path.is_file() or path.stat().st_size:
            raise ValueError(f"Invalid local reference reader lock {path}")


if __name__ == "__main__":
    seed(PAPER/"run_settings/v6_release/cache/methylation", CACHE/"methylation")
    seed_reference(PAPER/"oncotracer_outputs/ONT_Fresh/reference", CACHE/"reference")
    args = SimpleNamespace(image=release_image(),methylation_caller="modkit",accept_sturgeon_license=True)
    prepare_for_launch(CACHE, ["marlin","sturgeon"], args)
    seed(PAPER.parent/"references/quilt2-grch38", CACHE/"quilt2")
