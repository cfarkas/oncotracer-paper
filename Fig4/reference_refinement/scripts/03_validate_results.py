from pathlib import Path
import runpy,sys
root=Path(__file__).resolve().parents[1]
sys.argv += ["--root",str(root),"--validate"]
runpy.run_path(str(Path(__file__).resolve().parents[1] / "scripts/benchmark.py"),run_name="__main__")
