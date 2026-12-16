from pathlib import Path
import runpy,sys
root=Path(__file__).resolve().parent
sys.argv += ["--root",str(root)]
runpy.run_path(str(Path(__file__).resolve().parent / "scripts/benchmark.py"),run_name="__main__")
