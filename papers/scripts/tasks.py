"""Task definitions shared by corpus preparation, fitting and local inference."""

PLOT_RULES = [
    ("heatmap", r"heat[- ]?maps?"),
    ("box plot", r"box[ -]?(?:and[- ]whisker )?plots?|box[- ]and[- ]whisker"),
    ("scatter plot", r"scatter[ -]?(?:plots?|diagrams?)"),
    ("bar chart", r"bar[ -]?(?:graphs?|charts?|plots?)"),
    ("schematic", r"schematic(?: diagram| representation)?|workflow|flowchart"),
    ("violin plot", r"violin[ -]?(?:plots?|diagrams?)"),
    ("density plot", r"density[ -](?:plots?|curves?)|kernel density"),
    ("forest plot", r"forest[ -]?plots?"),
    ("survival curve", r"Kaplan[ –-]Meier(?: curves?)?|survival curves?"),
    ("ROC curve", r"ROC curves?|receiver operating characteristic(?:\s*\(ROC\))? curves?"),
    ("volcano plot", r"volcano[ -]?plots?"),
    ("histogram", r"histograms?"),
    ("line plot", r"line (?:plots?|graphs?|charts?)"),
]
PLOT = (
    "Choose a single figure form for the comparison. Use only the form name. Options are "
    + ", ".join(p for p, _ in PLOT_RULES)
    + ".\n"
)
EDIT = "Edit one sentence for a genomics paper. Keep its facts, numbers, direction and uncertainty. Return the sentence alone.\n"
TITLE = "Write one short figure heading for this caption. Name the comparison and use sentence case. Return the heading alone.\n"
PROMPTS = {"edit": EDIT, "heading": TITLE, "chart": PLOT}
