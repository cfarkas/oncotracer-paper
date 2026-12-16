"""Keep the original plate and an optional expanded-data rendering separate."""

from pathlib import Path
import os

FIGURE = Path(__file__).resolve().parents[1]
BASE = Path(os.environ.get("FIG7_OUTPUT", FIGURE)).resolve()
if BASE != FIGURE and not BASE.is_relative_to(FIGURE / "updates"):
    raise ValueError("Expanded-data figures must stay in Fig7/updates")
EXPANDED = BASE != FIGURE
