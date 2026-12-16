"""Read the fixed test example, donor features and results without rerunning selection."""

import sys
import pandas as pd
from matplotlib.patches import Rectangle
from plots import (
    BLUE,
    GRAY,
    INK,
    LinearSegmentedColormap,
    PAPER,
    PLUM,
    RAMP,
    RUST,
    TEAL,
    finish,
    module,
    np,
    plt,
)
import json
from matplotlib.colors import Normalize

plt.rcParams.update(
    {
        "font.family": "Liberation Sans",
        "text.color": INK,
        "axes.labelcolor": INK,
        "xtick.color": INK,
        "ytick.color": INK,
    }
)


def page(w, h):
    f = plt.figure(figsize=(w / 72, h / 72))
    a = f.add_axes([0, 0, 1, 1], xlim=(0, w), ylim=(h, 0))
    a.set_axis_off()
    return f, a


def txt(a, x, y, text, size=8.7, c=INK, b=False, ha="left", **kw):
    a.text(x, y, text, fontsize=size, ha=ha, va="center", color=c, weight="bold" if b else "normal", **kw)


def line(a, x, y, xx, yy, c="#a1b2b6", lw=0.55, **kw):
    a.plot([x, xx], [y, yy], lw=lw, c=c, solid_capstyle="butt", **kw)


def rect(a, x, y, w, h, c, lw=0, ec=INK):
    a.add_patch(Rectangle((x, y), w, h, fc=c, lw=lw, ec=ec))


def arrow(a, x, y, xx, yy, c=INK):
    a.annotate(
        "",
        xy=(xx, yy),
        xytext=(x, y),
        arrowprops=dict(arrowstyle="-|>", shrinkA=0, shrinkB=0.1, color=c, lw=0.85, mutation_scale=7.7),
    )


def matrix(a, x, y, w, h, arr, scale, delta=0.26):
    nr, nc = arr.shape
    for (i, j), v in np.ndenumerate(arr):
        col = scale(v) if np.isfinite(v) else "#b9c1c6"
        rect(a, x + w * j / nc, y + h * i / nr, w / nc - delta, h / nr - delta, col)


def ramp(a, x, y, w, scale, labels):
    matrix(a, x, y, w, 4, np.linspace(0, 1, 70)[None, :], scale, 0)
    for j, text in enumerate(labels):
        txt(a, x + j * w / (len(labels) - 1), y + 10, text, 7.25, GRAY, ha="center")


# Keys are the archived identifiers. Only display labels change between figures.
BLOOD_TYPES = {
    "Naive B cell": "Naïve B cell",
    "Memory B cell": "Memory B cell",
    "Naive CD4 T cell": "Naïve CD4 T cell",
    "Memory CD4 T cell": "Memory CD4 T cell",
    "Regulatory T cell": "Regulatory T cell",
    "Naive CD8 T cell": "Naïve CD8 T cell",
    "Memory CD8 T cell": "Memory CD8 T cell",
    "NK cell": "NK cell",
    "Neutrophil": "Neutrophil",
    "Eosinophil": "Eosinophil",
    "Basophil": "Basophil",
    "Monocyte": "Monocyte",
    "Erythroid progenitor": "Erythroid progenitor",
    "Megakaryocyte": "Megakaryocyte",
    "HSC/MPP": "HSC/MPP",
    "Lymphoid progenitor": "Lymphoid progenitor",
    "Myeloid progenitor": "Myeloid progenitor",
}


def fraction_plot(a, z, example):
    # The feature order in the trained models is alphabetical. Use names to
    # reorder each output, just as for the reference methylation matrix.
    labels = example["states"]
    assert len(labels) == 17 and set(labels) == set(BLOOD_TYPES)
    estimates = pd.DataFrame(z["predictions"], index=labels).loc[list(BLOOD_TYPES)]
    np.testing.assert_allclose(estimates.sum(), 1, atol=1e-5)
    txt(a, 238, 135, "DNA fraction (%)", 9.0, INK, True)
    txt(a, 338, 135, "ED", 8.9, BLUE, True, "center")
    txt(a, 370, 135, "BRM", 8.9, RUST, True, "center")
    x0, width = 321, 61
    for t in (0, 50, 100):
        x = x0 + width * t / 100
        line(a, x, 148, x, 302, "#bac9ce", 0.5)
        txt(a, x, 311, str(t), 7.8, GRAY, False, "center")
    for i, (name, row) in enumerate(estimates.iterrows()):
        y = 152.5 + 9.1 * i
        txt(a, x0 - 5, y, BLOOD_TYPES[name], 7.7, INK, False, "right")
        if i in (2, 7, 8, 12, 14):
            line(a, 235, y - 4.55, 382, y - 4.55, "#d9e3e6", 0.55)
        for j, (key, col) in enumerate([("encoder_decoder", BLUE), ("BRM", RUST)]):
            val = float(row[key])
            if val > 0:
                rect(a, x0, y - 3.45 + 3.65 * j, width * val, 3.15, col)
    line(a, x0, 302, x0 + width, 302, INK, 0.65)


def method_inputs(a, m, d, e, z):
    m.heading(a, "A", "Blood cell fractions from low-coverage methylomes")
    teal = LinearSegmentedColormap.from_list("ref", RAMP)
    for x, w, name, c in [
        (8, 208, "Sorted blood cells", TEAL),
        (231, 164, "Nanopore coverage", BLUE),
        (411, 226, "Simulated blood DNA mixtures", INK),
    ]:
        txt(a, x, 35, name, 10.2, c, True)
        line(a, x, 44, x + w, 44, c, 1)

    # Rows follow the 17 labels in the fraction plot. The 76 units govern splitting.
    order = [e["states"].index(name) for name in BLOOD_TYPES]
    matrix(a, 8, 50, 48, 60, z["ref"][order], teal)
    assert d["groups"] == d["donor_groups"] + d["study_blocks"]
    for i, label in enumerate([
        f"{d['profiles']} methylation profiles",
        f"{d['blood_types']} blood cell types · {d['studies']} studies",
        f"{d['groups']} groups for train/test splits",
        f"{d['donor_groups']} donor groups + {d['study_blocks']} whole studies",
    ]):
        txt(a, 63, 53 + 12*i, label, 8.55 if i == 0 else 8.05, INK, i == 0)
    ramp(a, 68, 97, 128, teal, ["0", "50", "100%"])

    # Clinical libraries provide depth. Only the references supply methylation rates.
    matrix(a, 231, 50, 64, 60, z["masks"], lambda v: BLUE if v else "#e3eaed")
    txt(a, 302, 54, f"{d['coverage_masks']} clinical libraries", 8.25, INK, True)
    txt(a, 302, 67, "CpG coverage", 8.3)
    txt(a, 302, 79, f"{z['masks'].shape[1]} regions shown", 8.1)
    for j, (name, col) in enumerate([("Covered", BLUE), ("Unmeasured", "#e3eaed")]):
        rect(a, 302, 88 + 13*j, 7, 7, col)
        txt(a, 314, 91.5 + 13*j, name, 8)

    txt(a, 411, 54, "Each cell type contributes a known DNA fraction", 8.35)
    for j, (n, name) in enumerate([
        (d["regions"], "genomic regions in the final fit"),
        (d["training_mixtures"], "ED training mixtures"),
        (d["validation_mixtures"], "ED inner validation mixtures"),
    ]):
        txt(a, 451, 71 + 16*j, f"{n:,}", 10.1, INK, True, "right")
        txt(a, 462, 71 + 16*j, name, 8.8)
    line(a, 7, 120, 640, 120)
    txt(a, 8, 135, "ED", 10.5, BLUE, True)
    txt(a, 38, 135, "Supervised encoder–decoder", 10.2, INK, True)
    txt(a, 8, 157, "Methylation", 8.4)
    txt(a, 8, 171, "Read depth", 8.4)
    txt(a, 8, 185, "Coverage mask", 8.4)
    # Nodes represent layers. Widths below the layers report their actual dimensions.
    columns = [(82, 7), (108, 6), (134, 5), (160, 3)]
    for (x, n), (xx, q) in zip(columns[:-1], columns[1:]):
        for i in np.linspace(153, 190, n):
            for j in np.linspace(158 if q < 5 else 153, 185 if q < 5 else 190, q):
                line(a, x, i, xx, j, "#9fbacc", 0.34)
    for (x, n), label in zip(columns, [f"3 × {d['regions']:,}", *z["encoder_units"]]):
        y = np.linspace(158 if n < 5 else 153, 185 if n < 5 else 190, n)
        a.scatter([x] * n, y, fc=BLUE, s=18, ec="white", lw=0.48, zorder=4)
        txt(
            a, x + 7 if x == 82 else x, 201, str(label), 7.7, GRAY, True, "right" if x == 82 else "center"
        )
    for j, desc in enumerate([f"{z['parent_groups']} lineages", f"{z['types']} cell types"]):
        yy = 160 + j * 24
        arrow(a, 164, 171, 170, yy, BLUE)
        txt(a, 173, yy, desc, 7.85, BLUE, True)
    txt(a, 8, 223, "BRM", 10.5, RUST, True)
    txt(a, 38, 223, "Bayesian read mixture", 10.2, INK, True)
    for i, (meth, n) in enumerate(zip(z["counts"]["meth"][:3], z["counts"]["calls"][:3])):
        yy = 248 + 17 * i
        txt(a, 8, yy, f"{meth}/{n}", 8.4, RUST, True)
        for k in range(n):
            a.scatter(39 + k * 3.3, yy, s=8, ec=RUST, lw=0.45, fc=RUST if k < meth else "white")
    txt(a, 8, 304, "Modified / total CpG calls", 8.2, GRAY)
    arrow(a, 127, 265, 144, 265, RUST)
    matrix(a, 150, 241, 40, 48, z["ref"][order], teal)
    txt(a, 198, 260, "Fit to", 8.0)
    txt(a, 198, 273, "atlas", 8.0)
    txt(a, 229, 304, f"{z['measured_regions']:,} covered regions", 8.1, GRAY, False, "right")
    line(a, 232, 129, 232, 314)
    fraction_plot(a, z, e)
    line(a, 391, 130, 391, 313)
    txt(a, 406, 135, "Held-out mixture", 10.4, INK, True)
    txt(a, 637, 135, "GSE184269", 9, GRAY, True, "right")
    txt(a, 406, 153, "EB50 = (ED + BRM) / 2 for each cell type", 9, PLUM, True)
    colors = [BLUE, TEAL, "#d68c39", "#dee4e6"]
    for i, (name, field) in enumerate(
        [("Known", "known"), ("ED", "encoder_decoder"), ("BRM", "BRM"), ("EB50", "estimated")]
    ):
        x = 447
        y = 171 + 25 * i
        txt(a, 439, y + 8, name, 8.9, PLUM if i == 3 else INK, True, "right")
        for j, (g, c) in enumerate(zip(e["groups"], colors)):
            w = g[field] * 189
            if w > 0:
                rect(a, x, y, w, 16, c, 0.73, "black")
            if not j:
                txt(a, x + w / 2, y + 8, f"{100 * g[field]:.1f}%", 8.6, "white", True, "center")
            x += w
        assert abs(x - 636) < 0.002
    for i, (g, c) in enumerate(zip(e["groups"], colors)):
        x = 407 + 116 * (i % 2)
        y = 274 + (i // 2) * 17
        rect(a, x, y, 9, 8, c, 0.46)
        txt(a, x + 14, y + 4, g["label"].replace("Naive", "Naïve"), 8.5)
    txt(a, 406, 311, "Fraction error", 8.5, GRAY)
    txt(a, 636, 311, f"{e['error_pp']:.1f} percentage points", 8.5, INK, True, "right")


def three():
    m = module("Supp3/scripts/06_render.py", "blood_design")
    b = PAPER / "Fig4/read_attention/source_data"
    data = pd.read_table(b / "performance.tsv")
    data, _ = m.followup.append_benchmarks(PAPER, data, pd.read_table(b / "per_type.tsv"))
    d = json.loads((b / "decision.json").read_text())
    log = json.loads((PAPER / "Supp3/provenance/rendering.json").read_text())
    design, ex = log["training_design"], log["benchmark_example"]
    z, _ = m.diagram_inputs(PAPER, PAPER / "Fig4/blood_strategies/run_20261128", design, ex)
    methods = [v for v in m.blood_shortlist(data, d) if v in m.NAMES and v != "shrunk_consensus"]
    f, a = page(648, 886)
    method_inputs(a, m, design, ex, z)
    m.art.TINT = ["#f6f8f9"] * 4
    m.F1 = LinearSegmentedColormap.from_list("F1", ["#f8fbfc", "#a6d5dd", "#377caa", "#113e6a"])
    m.ERROR = LinearSegmentedColormap.from_list("Error", ["#fff9f2", "#f5cf9a", "#de803c", "#963611"])
    m.curves(f, a, pd.read_table(PAPER / "Supp3/source_data/panel_B_learning_curves.tsv"), methods, z)
    m.blood_scores(a, data, d, methods)
    m.brain_scores(a, data, d)
    finish(f, "Supp3")


def five():
    m = module("Supp5/scripts/render.py", "layer_render")
    lib = module("run_settings/paper_figures/single_layer_diagnosis.py", "diagnosis")
    truth, calls, scores, matrices, bits = m.dataset()
    f, a = page(*m.PAGE)
    m.heading(a, "A", "Molecular features used for each donor")
    counts = lib.read("analyses/single_layer_diagnosis/direct_substitution_counts.tsv")
    counts = counts[counts.policy.eq("low_depth")].set_index("library_id").loc[truth.index]
    sbs = counts.iloc[:, -6:].div(counts.observed_snvs.where(counts.meets_20_snvs.eq(1)), axis=0)
    cn = lib.native_copy().loc[truth.index]
    meth = lib.eb50().loc[truth.index]
    assert tuple(cn.columns) == tuple(range(1, 23))
    assert tuple(sbs.columns) == ("C>A", "C>G", "C>T", "T>A", "T>C", "T>G")
    assert len(meth.columns) == 17 and set(meth.columns) == set(BLOOD_TYPES)
    assert list(truth.truth) == ["ALL"] * 6 + ["AML"] * 3 + ["Control"] * 7
    # Transpose every input so the 16 donor columns have the same order as B.
    # Split only the rows of the 17-type heatmap, leaving all 16 donors in each block.
    meth = meth.loc[:, list(BLOOD_TYPES)].rename(columns=BLOOD_TYPES)
    scales = [
        LinearSegmentedColormap.from_list("copy", ["#1d568a", "#fafafa", "#ac4429"]),
        LinearSegmentedColormap.from_list("sbs", ["#fff6e8", "#d68337", "#74230f"]),
        LinearSegmentedColormap.from_list("dna", RAMP),
    ]
    limits = [(-0.4, 0.4), (0, 0.5), (0, 1)]
    txt(a, 634, 11, "16 donors", 8.8, GRAY, True, "right")
    rect(a, 483, 7, 7, 7, "#b9c1c6")
    txt(a, 495, 11, "Missing", 8.0, GRAY)
    for k, (x, end, lab, rx, rw, key) in enumerate(
        [
            (10, 141, "Copy number", 87, 49, ["−0.4", "0", "0.4"]),
            (155, 292, "Substitutions", 229, 55, ["0", "25", "50%"]),
            (304, 636, "Methylation   ·   17 blood cell types", 543, 78, ["0", "25", "100%"]),
        ]
    ):
        txt(a, x, 36, lab, 9.75, m.HUES[k], True)
        ramp(a, rx, 29, rw, scales[k], key)
        line(a, x, 49, end, 49, m.HUES[k], 0.95)
    txt(a, 532, 36, "EB50", 8.6, m.HUES[2], True, "right")
    for k, x, w, block in [
        (0, 39, 102, cn),
        (1, 184, 108, sbs),
        (2, 380, 83, meth.iloc[:, :8]),
        (2, 553, 83, meth.iloc[:, 8:]),
    ]:
        assert block.index.equals(truth.index)
        y, h = 66, 77
        for center, label in [(3, "ALL"), (7.5, "AML"), (12.5, "Ctrl")]:
            txt(a, x + w * center / 16, 58, label, 7.55, GRAY, True, "center")
        val = Normalize(*limits[k], clip=True)(block.T.to_numpy())
        if k == 2:
            val = np.sqrt(val)  # The midpoint of the color scale is 25% DNA.
        matrix(a, x, y, w, h, val, scales[k], 0.27)
        for j, name in enumerate(block.columns):
            if k == 0 and name not in (1, 5, 10, 15, 20):
                continue
            label = str(name).replace(">", "→")
            txt(a, x - 4, y + h * (j + 0.5) / block.shape[1], label, 7.8, INK, False, "right")
        for i in (6, 9):
            line(a, x + w * i / 16, y, x + w * i / 16, y + h, "white", 1.2)
    txt(a, 14, 104, "Autosome", 8.0, GRAY, False, "center", rotation=90)
    line(a, 10, 150, 638, 150)
    txt(a, 11, 163, "Leave one donor out", 9.5, INK, True)
    for i in range(len(truth)):
        rect(a, 12 + i * 10.5, 174, 8, 11, INK if i == 0 else "#a6c1cd", 0.4)
    txt(a, 11, 196, "1 test donor", 8.3, INK, True)
    txt(a, 84, 196, "15 training donors", 8.3, GRAY)
    arrow(a, 189, 179, 218, 179)
    txt(a, 230, 170, "Standardize each feature", 9, INK, True)
    txt(a, 230, 186, "Use the training mean and SD", 8.6, GRAY)
    arrow(a, 375, 179, 405, 179)
    txt(a, 419, 170, "Assign the closest group mean", 9, INK, True)
    txt(a, 419, 186, "ALL, AML or control  ·  repeat for all 16 donors", 8.6, GRAY)
    m.donor_panel(a, truth, calls)
    m.confusion_panel(a, scores, matrices)
    m.probability_panel(a, bits)
    m.platform_panel(a, scores)
    m.depth_panel(a, True)
    m.depth_panel(a, False)
    finish(f, "Supp5")


if __name__ == "__main__":
    five() if sys.argv[1] == "Supp5" else three()
