"""Render Figure 4: the methylation landscape and cohort-selected cell fractions.

Panel C shows the selected blood model and its specified comparison points.
Its conditional normal-reference allocations are not validated cell percentages.
"""

import collections, csv, html
from pathlib import Path
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import ConnectionPatch, Patch
from matplotlib.text import Text
from matplotlib.colors import to_rgba
from common import ROOT, PAPER, read_tsv, write_tsv, load_json, write_json, stamp, now
from publication_sources import resolve_sources
import cns_subtype_panel as cns_panel
import blood_donor_panel as donor_panel
import cohort_publication as cohorts

DECISION = load_json(cohorts.DATA / "decision.json")

SOURCES, CALLSET = resolve_sources(PAPER)
# Diagnosis corrections affect labels only. Keep extraction receipts bound to
# the original cohort manifest.
ANNOTATED = {**SOURCES, **{role: Path(item["path"]) for role,item in CALLSET.get("clinical_annotations",{}).items()}}

BENCH = ROOT / "benchmark"
INT = ROOT / "integration"
SUPP = PAPER / "Supp3"
STYLE = dict(
    panel_title=25,
    map_label=14.5,
    map_leader_width=1.15,
    map_point_area=300,
    comparison_point_area=48,
    axis_label=14,
    sample_label=13,
    small_tick=11.5,
    cell_title=14,
    lineage_title=14.5,
    legend=13.5,
    depth=11.5,
)
FINE_X = 0.385
FINE_WIDTH = 0.590
PARENT = {
    "B": "#2876A8",
    "T": "#CF5D36",
    "NK": "#338265",
    "Myeloid": "#8064A2",
    "Erythroid": "#B49A27",
    "Meg/Ery": "#B49A27",
    "Megakaryocyte": "#D58B19",
    "Progenitor": "#756553",
    "Other references": "#D0D4D9",
    "Glial": "#8064A2",
    "Neuronal": "#B49A27",
    "Microglial": "#CF5D36",
    "Vascular": "#338265",
}
BLOOD_UPDATE = ROOT / "source_data/blood_model_update"
BLOOD_PALETTE = read_tsv(BLOOD_UPDATE / "cell_palette.tsv")
BLOOD_RESULTS = {(r["sample"], r["cell_type"]): r
                 for r in read_tsv(BLOOD_UPDATE / "patient_projections.tsv")}
BLOOD_DISPLAY = load_json(ROOT / "provenance/blood_model_display.json")
from clinical_overlay import verified_points
CLINICAL_POINTS = verified_points(BLOOD_RESULTS)
BLOOD_PROMOTED = BLOOD_DISPLAY.get("status") in {"benchmark_selected","benchmark_promoted_exploratory"}
BLOOD_METHOD = BLOOD_DISPLAY.get("display_method", "NNLS_matched_coverage_flat")
BLOOD_COMPARISON = BLOOD_DISPLAY.get("comparison_export_method", "MEnet_inspired_coverage_flat")
BLOOD_ATLAS = BLOOD_DISPLAY.get("reference_label", "blood_17states_7studies")

CNS_LABELS = {
    "Astro": "Astrocytes",
    "Oligo": "Oligodendrocytes",
    "OPC": "OPC",
    "Inh": "Inhibitory neurons",
    "Exc": "Excitatory neurons",
    "Micro": "Microglia",
    "Endo": "Endothelial cells",
}
CNS_COLORS = {
    "Astro": "#2876A8",
    "Oligo": "#8064A2",
    "OPC": "#B34F89",
    "Inh": "#B49A27",
    "Exc": "#318F9A",
    "Micro": "#CF5D36",
    "Endo": "#338265",
}
CNS_PARENT = cohorts.CNS_PARENT
SPECIMEN_ORDER = ("CNS tissue", "Bone marrow", "Blood")
SPECIMEN_BAR_COLOR = "#526A7B"
CLINICAL = {
    "Acute lymphoblastic leukemia": "#2876A8",
    "Acute myeloid leukemia": "#CF5D36",
    "CNS neoplasm": "#B34F89",
    "Non-oncological control": "#818A94",
}


def comparator_value(row):
    # The current projection table stores the original black-dot estimate separately from EB50.
    field = "comparison_fraction" if "comparison_fraction" in row else "neural_fraction"
    return float(row.get(field))


def styling(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(length=3.5, width=0.9)
    ax.set_axisbelow(True)


def place_labels(ax, maprows, xy):
    """Arrange full library identifiers in ordered columns outside the points."""
    ordered=np.argsort(xy[:,0],kind="stable")
    gaps=np.diff(xy[ordered,0])
    split=int(np.argmax(gaps))+1 if len(gaps) else 0
    banks=[ordered]
    if 3<=split<=len(ordered)-3 and gaps[split-1]>.20*np.ptp(xy[:,0]):
        banks=[ordered[:split],ordered[split:]]
    points=ax.transAxes.inverted().transform(ax.transData.transform(xy))
    for bank in banks:
        for side,idx in zip((-1,1),np.array_split(bank,2)):
            if not len(idx): continue
            target_x=np.min(points[bank,0])-.023 if side<0 else np.max(points[bank,0])+.023
            idx=idx[np.argsort(points[idx,1],kind="stable")]
            ys=points[idx,1]
            gap=min(.101,.90/max(len(ys)-1,1))
            # Find the closest monotone label locations with the required clearance.
            from scipy.optimize import isotonic_regression
            steps=np.arange(len(ys))*gap
            packed=isotonic_regression(ys-steps).x
            packed=np.clip(packed,.055,.945-steps[-1])+steps
            for k, y in zip(idx, packed):
                sample = maprows[k]["sample"]
                color = maprows[k]["color"]
                anchor = (target_x, y)
                # Start at the inner edge of the label and end at the rim of the dot.
                leader = ConnectionPatch(
                    anchor, xy[k], ax.transAxes, ax.transData, arrowstyle="-",
                    shrinkA=2, shrinkB=np.sqrt(STYLE["map_point_area"]) / 2 + .5,
                    linewidth=STYLE["map_leader_width"], color=color, alpha=.8,
                    zorder=2, gid="map-leader-" + sample,
                )
                ax.add_artist(leader)
                ax.text(
                    *anchor, sample, transform=ax.transAxes,
                    ha="right" if side < 0 else "left", va="center",
                    fontsize=STYLE["map_label"], fontweight="bold", color=color,
                    zorder=6, gid="map-label-" + sample,
                )



def clinical_group(r):
    if r["analysis_role"] == "control":
        return "Non-oncological control"
    if r["domain"] == "CNS":
        return "CNS neoplasm"
    if "lymphoblastic" in r["clinical_diagnosis"].lower():
        return "Acute lymphoblastic leukemia"
    if "myeloid leukemia" in r["clinical_diagnosis"].lower():
        return "Acute myeloid leukemia"
    raise ValueError(f"Unrecognized blood diagnosis for {r['sample']}")


def bold_numbers(fig):
    for ax in fig.axes:
        for t in ax.get_xticklabels() + ax.get_yticklabels():
            try:
                float(t.get_text().replace("−", "-"))
            except ValueError:
                continue
            t.set_fontweight("bold")


def composition_panels(fig, blood, cns, lineages, native, menet, labels, depth):
    bounds = {}
    shown = []
    order = ["B", "T", "NK", "Myeloid", "Erythroid", "Megakaryocyte", "Progenitor"]
    available = {r["sample"] for r in lineages if r["fraction"] not in ("", "NA")}
    for domain, names, letter, fineletter, y, h, heading in [
        ("blood", blood, "B", "C", 0.405, 0.320, 0.758),
        ("CNS", cns, "D", "E", 0.100, 0.150, 0.290),
    ]:
        parents = order if domain == "blood" else ["Glial", "Neuronal", "Microglial", "Vascular"]
        fig.text(
            0.035,
            heading,
            letter
            + "  "
            + ("Blood / marrow" if domain == "blood" else "CNS")
            + (" · EB50" if domain == "blood" else " · " + cohorts.LABELS[DECISION["CNS"]]),
            fontsize=STYLE["panel_title"],
            fontweight="bold",
            va="top",
        )
        fig.text(
            FINE_X,
            heading,
            fineletter
            + "  "
            + (
                "Blood cell-type projections"
                if domain == "blood"
                else "Brain cell-type projections"
            ),
            fontsize=STYLE["panel_title"],
            fontweight="bold",
            va="top",
        )
        if domain == "blood":
            legend = fig.add_axes([FINE_X, 0.722, FINE_WIDTH, 0.016])
            legend.set_axis_off()
            estimate_label = BLOOD_DISPLAY.get("bar_label", "NNLS")
            if BLOOD_DISPLAY.get("adopted_method") == "encoder_BRM_consensus":
                estimate_label = "50:50 consensus (mean of encoder–decoder and Bayesian read mixture estimates)"
            comparison_label = BLOOD_DISPLAY.get("comparison_label", "Retrained model (MEnet-inspired)")
            if BLOOD_COMPARISON == "previous_Figure4_NNLS":
                comparison_label = "NNLS"
            key = legend.legend(handles=[
                Patch(fc="#DCE1E6", label="Parent (lineage total)"),
                Patch(fc="#8064A2", label=estimate_label),
                Line2D([], [], marker="o", ls="", color="black", markersize=7, label=comparison_label),
             ] + ([Line2D([], [], marker="o", ls="", color="#006BFF", markersize=8,
                                label="Matched clinical estimate")] if CLINICAL_POINTS else []),
                ncol=4, loc="center left", frameon=False, fontsize=12.5,
                handlelength=1.1, borderaxespad=0, columnspacing=1.5)
            for text, role in zip(key.get_texts(), ("parent", "estimate", "comparison", "clinical")):
                text.set_gid("blood-projection-key-" + role)
        ax = fig.add_axes([0.065, y, 0.270, h])
        bounds[domain + "_broad"] = [0.065, y, 0.270, h]
        styling(ax)
        ax.set_xlim(-0.6, len(names) - 0.4)
        ax.set_ylim(0, 119)
        ax.set_yticks([0, 25, 50, 75, 100])
        ax.set_ylabel("Reference DNA contribution (%)", fontsize=STYLE["axis_label"])
        ax.set_xticks(
            range(len(names)),
            names,
            rotation=60,
            ha="right",
            fontsize=STYLE["sample_label"],
        )
        ax.tick_params(axis="x", pad=29)
        ax.spines["left"].set_bounds(0, 100)
        ax.grid(axis="y", color="#E8EAED", lw=0.6)
        ax.text(
            -0.5,
            124 if domain == "CNS" else 116,
            "Depth (×)",
            fontweight="bold",
            fontsize=14.5,
            va="bottom",
        )
        for i, sid in enumerate(names):
            ax.text(
                i,
                -0.025,
                str(i + 1),
                transform=ax.get_xaxis_transform(),
                ha="center",
                va="top",
                fontweight="bold",
                fontsize=14,
            )
            t = ax.text(
                i,
                102,
                depth[sid]["depth_label"],
                rotation=90,
                ha="center",
                va="bottom",
                fontweight="bold",
                fontsize=STYLE["depth"],
            )
            t.set_gid("ont-depth-" + sid)
            if sid not in available:
                ax.bar(i, 100, width=0.78, color="#D9DDE2", edgecolor="white")
                ax.text(
                    i,
                    50,
                    "NA",
                    ha="center",
                    va="center",
                    rotation=90,
                    fontweight="bold",
                )
                continue
            bottom = 0
            sample_rows = (r for r in lineages if r["sample"] == sid)
            for r in sorted(sample_rows, key=lambda row: parents.index(row["lineage"])):
                cell = r["lineage"]
                v = float(r["fraction"])
                color = PARENT[cell]
                patch = ax.bar(
                    i,
                    100 * v,
                    bottom=100 * bottom,
                    width=0.78,
                    color=color,
                    edgecolor="white",
                    lw=0.4,
                )[0]
                patch.set_gid("composition-broad-" + sid + "-" + cell)
                shown.append(
                    dict(
                        sample=sid,
                        domain=domain,
                        level="broad",
                        parent=cell,
                        cell_type=cell,
                        fraction=v,
                        left=bottom,
                        color=color,
                        method=r["method"],
                        atlas=r["atlas"],
                        parent_fraction=v,
                        within_parent_percent=100.0 if v > 1e-12 else "NA",
                        displayed_percent=100 * v,
                        axis_maximum_percent=100.0,
                        plot_geometry="vertical_stack",
                        interpretation="Conditional reference DNA fraction",
                    )
                )
                bottom += v
            if not np.isclose(bottom, 1, atol=1e-5):
                raise ValueError("Nonconserved native composition " + sid)
        la = fig.add_axes(
            [
                0.065,
                0.298 if domain == "blood" else 0.005,
                0.27,
                0.035 if domain == "blood" else 0.028,
            ]
        )
        la.set_axis_off()
        la.legend(
            handles=[Patch(fc=PARENT[k], label=k) for k in parents],
            frameon=False,
            ncol=4 if domain == "blood" else 2,
            fontsize=11.5 if domain == "blood" else STYLE["legend"],
            loc="upper left",
            handlelength=1,
            columnspacing=1,
            borderaxespad=0,
        )
        if domain == "blood":
            cellrows = BLOOD_PALETTE
            rowgroups = [["B", "NK", "Erythroid", "Megakaryocyte"], ["T"], ["Myeloid", "Progenitor"]]
            rowys = [0.596, 0.455, 0.318]
            ph = 0.087
            bounds[domain + "_fine"] = [FINE_X, 0.318, FINE_WIDTH, 0.365]
        else:
            cellrows = [
                dict(
                    cell_type=c,
                    broad_lineage=CNS_PARENT[c],
                    display_label=CNS_LABELS[c],
                    color=CNS_COLORS[c],
                )
                for c in CNS_LABELS
            ]
            rowgroups = [["Glial", "Microglial"], ["Neuronal", "Vascular"]]
            rowys = [0.160, 0.030]
            ph = 0.070
            bounds[domain + "_fine"] = [FINE_X, 0.030, FINE_WIDTH, 0.200]
        # Gray background bars show the same method's
        # parent contribution, so children and parents can be compared directly.
        values = {}
        for sid in names:
            if sid not in available:
                continue
            for r in cellrows:
                c = r["cell_type"]
                v = (
                    float(BLOOD_RESULTS[sid, c].get("selected_fraction", BLOOD_RESULTS[sid, c]["nnls_fraction"]))
                    if domain == "blood"
                    else float(
                        next(
                            x["fraction"]
                            for x in native
                            if x["sample"] == sid and x["cell_type"] == c
                        )
                    )
                )
                values[sid, c] = v
        for row, groups in enumerate(rowgroups):
            rr = [
                r for parent in groups for r in cellrows if r["broad_lineage"] == parent
            ]
            n = len(rr)
            # Keep long y ticks (e.g. 37.5) outside the neighbouring plot.
            gap = .026 if domain == "CNS" else (.021 if n <= 5 else .019)
            ww = (FINE_WIDTH - gap * (n - 1)) / n
            yy = rowys[row]
            # A short line and heading collect the mini-plots belonging to each lineage.
            for parent in groups:
                ix = [i for i, r in enumerate(rr) if r["broad_lineage"] == parent]
                left = FINE_X + min(ix) * (ww + gap)
                right = FINE_X + max(ix) * (ww + gap) + ww
                fig.add_artist(
                    Line2D(
                        [left, right],
                        [yy + ph + 0.022] * 2,
                        transform=fig.transFigure,
                        color=PARENT.get(parent, "#717880"),
                        lw=3,
                    )
                )
                fig.text(
                    left,
                    yy + ph + 0.028,
                    parent,
                    fontsize=STYLE["lineage_title"],
                    fontweight="bold",
                    color="black",
                    va="bottom",
                )
            for col, r in enumerate(rr):
                c = r["cell_type"]
                parent = r["broad_lineage"]
                color = r["color"]
                maximum = (
                    max(
                        sum(
                            values[sid, x["cell_type"]]
                            for x in cellrows
                            if x["broad_lineage"] == parent
                        )
                        for sid in names
                        if sid in available
                    )
                    * 100
                )
                if domain == "blood":
                    maximum = max([maximum]+[CLINICAL_POINTS.get((sid,c),0) for sid in names])
                    maximum = max(maximum, max(
                        100 * comparator_value(BLOOD_RESULTS[sid, x["cell_type"]])
                        for sid in names if sid in available
                        for x in cellrows if x["broad_lineage"] == parent))
                limit = next(
                    (
                        v
                        for v in [1, 2, 5, 10, 20, 25, 50, 75, 100]
                        if v >= maximum * 1.04
                    ),
                    100,
                )
                ax = fig.add_axes([FINE_X + col * (ww + gap), yy, ww, ph])
                styling(ax)
                ax.spines[["left", "bottom"]].set_linewidth(1.5)
                ax.set_ylim(0, limit)
                ax.set_xlim(-0.65, len(names) - 0.35)
                ax.set_yticks(
                    [0, limit / 2, limit],
                    [f"{v:g}" for v in [0, limit / 2, limit]],
                    fontsize=STYLE["small_tick"],
                )
                if domain == "blood":
                    sample_ticks = sorted({v for v in (1, 4, 8, 12, 14, len(names))
                                           if 1 <= v <= len(names)})
                else:
                    sample_ticks = [v for v in (1, 3, 5, 7) if v <= len(names)]
                ax.set_xticks([v - 1 for v in sample_ticks], sample_ticks,
                              fontsize=STYLE["small_tick"])
                if domain == "blood":
                    for number, tick_label in zip(sample_ticks, ax.get_xticklabels()):
                        tick_label.set_gid(f"blood-sample-tick-{row}-{col}-{number}")
                        # Keep 14 centered on its bar in the seven-column lineage row.
                        if n > 5 and number in (12, 16):
                            tick_label.set_ha("right" if number == 12 else "left")
                ax.tick_params(length=3.5, pad=3)
                ax.grid(axis="y", color="#ECEEF0", lw=0.5)
                titlecolor = {
                    "#A6CEE3": "#347B9B",
                    "#E5C494": "#94652D",
                    "#D0D4D9": "#626B76",
                    "#76B7B2": "#367D79",
                }.get(color, color)
                t = ax.set_title(
                    r["display_label"],
                    loc="left",
                    fontsize=STYLE["cell_title"],
                    fontweight="bold",
                    color=titlecolor,
                    pad=7,
                )
                t.set_gid("cell-title-" + domain + "-" + str(row) + "-" + str(col))
                for i, sid in enumerate(names):
                    if sid not in available:
                        ax.text(
                            i,
                            limit / 2,
                            "NA",
                            ha="center",
                            va="center",
                            rotation=90,
                            fontsize=11,
                            color="black",
                        )
                        continue
                    v = values[sid, c]
                    mass = sum(
                        values[sid, x["cell_type"]]
                        for x in cellrows
                        if x["broad_lineage"] == parent
                    )
                    ax.bar(i, 100 * mass, width=0.84, color="#DCE1E6", edgecolor="none", lw=0, zorder=2)
                    bar = ax.bar(
                        i,
                        100 * v,
                        width=0.56,
                        color=color,
                        edgecolor="none",
                        lw=0,
                        zorder=3,
                    )[0]
                    bar.set_gid("composition-fine-" + sid + "-" + c.replace(" ", "-"))
                    if domain == "blood":
                        point = ax.scatter(i, 100 * comparator_value(BLOOD_RESULTS[sid, c]),
                                           s=STYLE["comparison_point_area"], c="black", edgecolors="white", linewidths=0.55,
                                           zorder=5, clip_on=False)
                        point.set_gid("blood-neural-point-" + sid + "-" + c.replace(" ", "-"))
                        if (sid,c) in CLINICAL_POINTS:
                            clinic = ax.scatter(i+0.21,CLINICAL_POINTS[sid,c],s=STYLE["comparison_point_area"]*1.25,
                                                c="#006BFF",edgecolors="white",linewidths=.75,zorder=6,clip_on=False)
                            clinic.set_gid("blood-clinical-point-"+sid+"-"+c.replace(" ","-"))
                    shown.append(
                        dict(
                            sample=sid,
                            domain=domain,
                            level="fine",
                            parent=parent,
                            cell_type=c,
                            fraction=v,
                            left=0.0,
                            color=color,
                            method=BLOOD_METHOD if domain=="blood" else next(v["method"] for v in lineages if v["sample"]==sid),
                            atlas=BLOOD_ATLAS if domain == "blood" else next(v["atlas"] for v in lineages if v["sample"]==sid),
                            parent_fraction=mass,
                            within_parent_percent=(
                                100 * v / mass if mass > 1e-12 else "NA"
                            ),
                            displayed_percent=100 * v,
                            axis_maximum_percent=limit,
                            plot_geometry="cell_minibar_with_native_parent_background",
                            interpretation=("Conditional allocation across normal blood reference states" if domain == "blood" else "Conditional CNS reference allocation with the lineage total in gray"),
                        )
                    )
                if col == 0:
                    ax.set_ylabel("Blood-reference allocation (%)" if domain == "blood" else "Reference DNA (%)", fontsize=12.5, labelpad=5)
    return bounds, shown


def separator_geometry(fig, ax, emb, selected):
    """Position an illustrative guide; never change or classify embedding points."""
    box=ax.get_position()
    physical=np.array([box.width*fig.get_figwidth(),box.height*fig.get_figheight()])
    if not selected:
        dx=.90*physical[1]/physical[0]*np.tan(np.deg2rad(15))
        endpoints=[[.62-dx/2,.05],[.62+dx/2,.95]]
        return dict(kind='visual guide, not classifier',degrees_from_vertical=15,
            placement='Original illustrative guide',known_CNS_outlier='LocalStudy20879c1ee3b8323a',
            endpoints_axes_fraction=endpoints)
    limits=np.array([ax.get_xlim(),ax.get_ylim()])
    medians={}
    for domain in ['blood','CNS']:
        points=np.array([[float(r['x']),float(r['y'])] for r in emb if r['domain']==domain])
        if not len(points):raise ValueError('Both domains are required for the visual guide')
        medians[domain]=(np.median(points,axis=0)-limits[:,0])/np.diff(limits,axis=1).ravel()
    center=(medians['blood']+medians['CNS'])/2
    delta=(medians['CNS']-medians['blood'])*physical
    if np.linalg.norm(delta)<1e-10:raise ValueError('Coincident domain medians have no meaningful separating visual guide')
    direction=np.array([-delta[1],delta[0]])
    direction/=np.linalg.norm(direction)
    axes_direction=direction/physical
    low,high=-np.inf,np.inf
    for value,slope in zip(center,axes_direction):
        if abs(slope)<1e-12:continue
        ends=sorted([(.05-value)/slope,(.95-value)/slope])
        low=max(low,ends[0]);high=min(high,ends[1])
    if not low<high:raise ValueError('Visual guide falls outside the embedding axes')
    endpoints=np.stack([center+low*axes_direction,center+high*axes_direction])
    angle=float(np.degrees(np.arctan2(abs(direction[0]),abs(direction[1]))))
    return dict(kind='visual guide, not classifier',degrees_from_vertical=angle,
        placement='Perpendicular to the line joining displayed domain medians, through their midpoint',
        endpoints_axes_fraction=endpoints.tolist(),domain_medians_axes_fraction={k:v.tolist() for k,v in medians.items()},
        geometry_changes_embedding=False,used_for_classification=False)


# Keep the investigator's specimen confirmation independent of panel F.
SPECIMEN_RECORD = ROOT / "source_data/LocalStudyd3ccfdd7cbda6efe_2_assays.json"
CONFIRMED_CNS = load_json(SPECIMEN_RECORD)


def figure_specimen(library):
    if library.get("sample") == CONFIRMED_CNS["sample"]:
        return CONFIRMED_CNS["plot_specimen"]
    source = library["specimen_compartment"]
    normalized = " ".join(source.casefold().replace("/", " ").split())
    marrow_labels = {"marrow", "bone marrow", "blood marrow", "peripheral blood bone marrow"}
    if normalized in marrow_labels:
        return "Bone marrow"
    if normalized == "peripheral blood" or (normalized == "unrecorded" and library.get("sample") in {"LocalStudyba5a4ba21eee0c65","LocalStudy65df3fbdd81bd81a"}):
        return "Blood"
    return source


def render():
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 13.5,
            "text.color": "black",
            "axes.labelcolor": "black",
            "xtick.color": "black",
            "ytick.color": "black",
            "axes.linewidth": 1,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "svg.fonttype": "none",
        }
    )
    inventory = read_tsv(ANNOTATED["library_inventory"])
    meta = {r["sample"]: r for r in inventory}
    emb = read_tsv(SOURCES["embedding"])
    context = {r["sample"]: r for r in read_tsv(ANNOTATED["sample_context"])}
    lineages, native = cohorts.compositions(BLOOD_RESULTS.values(), DECISION)
    depth = {r["sample"]: r for r in read_tsv(SOURCES["depth"])}
    labels = load_json(SUPP / "inputs/menet_model_manifest.json")["cell_labels"]
    menet = {
        (r["sample"], r["minor_cell_type"]): float(r["fraction"])
        for r in read_tsv(SOURCES["menet_fractions"])
    }
    order = ["B", "T", "NK", "Myeloid", "Erythroid", "Megakaryocyte", "Progenitor"]

    def key(sid):
        rs = [r for r in lineages if r["sample"] == sid and r["fraction"] != ""]
        r = max(rs, key=lambda r: float(r["fraction"]))
        return order.index(r["lineage"]), -float(r["fraction"]), sid

    blood = sorted([r["sample"] for r in inventory if r["domain"] == "blood"], key=key)
    cns_order = [
        "LocalStudy4a830837af728a1c",
        "LocalStudy83a15a5ff7b6633c",
        "LocalStudy64b2f616913a1491",
        "LocalStudyedcb7f25ddedac4a",
        "LocalStudya2d6a6a8276176f8",
        "LocalStudy82fd026e552a04d5",
        "LocalStudy20879c1ee3b8323a",
    ]
    cns_ids = {r["sample"] for r in inventory if r["domain"]=="CNS"}
    cns = [s for s in cns_order if s in cns_ids] + sorted(cns_ids-set(cns_order))
    groups = {}
    for row in inventory:
        if row["domain"] == "blood" and figure_specimen(row) == "Blood":
            if row["analysis_role"] == "control":
                groups[row["sample"]] = "control"
            elif row["analysis_role"] == "tumor" and "leukemia" in row["clinical_diagnosis"].lower():
                groups[row["sample"]] = "leukemia"
    donors, tests = donor_panel.compare(groups, native, [r["cell_type"] for r in BLOOD_PALETTE])
    all_comparison=donor_panel.all_contrast(inventory,native,[r["cell_type"] for r in BLOOD_PALETTE],groups)
    all_donors,all_tests,peripheral_sensitivity,all_targets=all_comparison
    donor_ids = set(donors["sample"]) | set(all_donors["sample"])
    diagnoses = {sid: donor_panel.DIAGNOSIS_LABELS.get(clinical_group(meta[sid]), "Other leukemia")
                 for sid in donor_ids}
    donor_height=donor_panel.layout_height(all_targets)
    donor_panel.cpg_influence(donors)
    fig = plt.figure(figsize=(24.4, 22))
    bounds = {}
    shown = []
    maprows = []
    fig.text(
        0.035,
        0.978,
        "A  Methylation landscape",
        fontsize=STYLE["panel_title"],
        fontweight="bold",
        va="top",
    )
    routes = read_tsv(cohorts.DATA / "cohort_assignments.tsv")
    ax = fig.add_axes([0.205, 0.790, 0.610, 0.156])
    xy = np.array([[float(r["x"]), float(r["y"])] for r in emb])
    for r, (x, y) in zip(emb, xy):
        recorded = clinical_group(meta[r["sample"]])
        ctx = context[r["sample"]]
        group = ctx["figure_group_override"] or recorded
        dot = ax.scatter(
            [x],
            [y],
            s=STYLE["map_point_area"],
            c=CLINICAL[group],
            edgecolor="black",
            lw=1.0,
            zorder=3,
        )
        dot.set_gid("methylation-tsne-" + r["sample"])
        maprows.append(
            dict(
                r,
                specimen=figure_specimen(meta[r["sample"]]),
                source_specimen_compartment=meta[r["sample"]]["specimen_compartment"],
                clinical_group=recorded,
                display_group=group,
                annotation_basis=ctx["figure_annotation_basis"],
                classifier=ctx["classifier"],
                methylation_class=ctx["top_class"],
                methylation_score=ctx["top_score"],
                color=CLINICAL[group],
            )
        )
    span = np.ptp(xy, axis=0)
    ax.set_xlim(xy[:, 0].min() - 0.215 * span[0], xy[:, 0].max() + 0.215 * span[0])
    ax.set_ylim(xy[:, 1].min() - 0.17 * span[1], xy[:, 1].max() + 0.17 * span[1])
    styling(ax)
    ax.set_xlabel("t-SNE 1",fontsize=13,labelpad=1)
    ax.set_ylabel("t-SNE 2",fontsize=13,labelpad=2)
    ax.tick_params(labelsize=10,length=2.5)
    from matplotlib.ticker import MaxNLocator
    ax.xaxis.set_major_locator(MaxNLocator(nbins=6,steps=[1,2,2.5,5,10],min_n_ticks=4))
    ax.yaxis.set_major_locator(MaxNLocator(nbins=4,min_n_ticks=3))
    separator=separator_geometry(fig,ax,emb,CALLSET['selected'])
    endpoints=np.array(separator['endpoints_axes_fraction'])
    guide=ax.plot(endpoints[:,0],endpoints[:,1],transform=ax.transAxes,
                  color='#777777',lw=1.6,linestyle=(0,(5,4)),zorder=1)[0]
    guide.set_gid("tsne-visual-separator")
    place_labels(ax, maprows, xy)
    leg=fig.add_axes([.026,.783,.145,.168])
    leg.set_axis_off()
    leg.text(0, 1, "Clinical diagnosis", fontsize=17, fontweight="bold", va="top")
    for i, (group, col) in enumerate(CLINICAL.items()):
        yy = 0.81 - i * 0.15
        leg.scatter(0.035, yy, c=col, s=145, edgecolors="black", lw=0.7)
        label = (
            group.replace("AML · MARLIN HOX Grp 4", "AML · MARLIN\nHOX group 4")
            .replace("Acute lymphoblastic leukemia", "Acute lymphoblastic\nleukemia")
            .replace("Acute myeloid leukemia", "Acute myeloid\nleukemia")
        )
        leg.text(0.11, yy, label, fontsize=14.5, va="center")
    leg.plot([.008,.062],[.034,.034],color="#777777",lw=1,ls="--")
    leg.text(.11,.034,"Visual guide",fontsize=12,va="center")
    leg.set_xlim(0, 1)
    leg.set_ylim(0, 1)
    # Count the libraries that appear on the map, in specimen order.
    specs = collections.Counter(figure_specimen(meta[r["sample"]]) for r in emb)
    sa = fig.add_axes([0.898, 0.808, 0.084, 0.130])
    sa.set_gid("specimen-library-counts")
    styling(sa)
    values = [specs[name] for name in SPECIMEN_ORDER]
    bars = sa.barh(SPECIMEN_ORDER, values, color=SPECIMEN_BAR_COLOR, edgecolor="none", linewidth=0, height=0.61)
    for bar, name, value in zip(bars, SPECIMEN_ORDER, values):
        bar.set_gid("specimen-bar-" + name.lower().replace(" ", "-"))
        sa.text(value + .37, bar.get_y() + bar.get_height() / 2, str(value),
                va="center", fontsize=20, fontweight="bold")
    sa.set_ylim(len(SPECIMEN_ORDER) - 0.4, -0.6)
    sa.set_xlim(0, max(values) + 2.3)
    sa.set_xticks(range(0, max(values) + 1, 2))
    sa.tick_params(axis="x", labelsize=16)
    sa.tick_params(axis="y", labelsize=18)
    sa.set_xlabel("Libraries", fontsize=19, labelpad=3)
    sa.set_title("Specimen", loc="left", fontsize=22, fontweight="bold", pad=12)
    bounds, shown = composition_panels(
        fig, blood, cns, lineages, native, menet, labels, depth
    )
    cns_rows = cns_panel.verified_rows(SOURCES)
    subtype_bounds = cns_panel.draw(fig, cns, cns_rows, STYLE["panel_title"], cohorts.LABELS[DECISION["CNS"]], donor_height)
    donor_panel.draw(fig, STYLE["panel_title"], all_comparison, diagnoses)
    row_extension = cns_panel.extra_row_height(len(cns))
    bounds = {key: cns_panel.upper_bounds(value, donor_height, row_extension) for key, value in bounds.items()}
    for axis in fig.axes:
        if not axis.axison:
            axis.set_xticks([])
            axis.set_yticks([])
    bold_numbers(fig)
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    outside = []
    nonblack = []
    for t in fig.findobj(Text):
        if not t.get_visible() or not t.get_text().strip():
            continue
        b = t.get_window_extent(renderer)
        if (
            b.x0 < -0.5
            or b.y0 < -0.5
            or b.x1 > fig.bbox.width + 0.5
            or b.y1 > fig.bbox.height + 0.5
        ):
            outside.append(t.get_text())
        if to_rgba(t.get_color())[:3] != (0, 0, 0) and not (
            t.get_gid() or ""
        ).startswith(("cell-title-","cns-percent-","map-label-")):
            nonblack.append(t.get_text())
    if outside or nonblack:
        raise ValueError((outside, nonblack))
    for ext in ["pdf", "png", "svg"]:
        fig.savefig(ROOT / f"Figure_4.{ext}", dpi=300, facecolor="white")
    donor_panel.export_details(donors, tests, cohorts.LABELS[DECISION["blood"]], diagnoses)
    plt.close(fig)
    donors.to_csv(donor_panel.DONORS, sep="\t", index=False, float_format="%.12g")
    tests.to_csv(donor_panel.RESULTS, sep="\t", float_format="%.12g")
    all_donors.to_csv(donor_panel.ALL_DONORS,sep="\t",index=False,float_format="%.12g")
    all_tests.to_csv(donor_panel.ALL_TESTS,sep="\t",float_format="%.12g")
    peripheral_sensitivity.to_csv(donor_panel.ALL_SENSITIVITY,sep="\t",float_format="%.12g")
    for r in shown:
        candidate = BLOOD_RESULTS.get((r["sample"], r["cell_type"])) if r["level"] == "fine" and r["domain"] == "blood" else None
        r["comparison_method"] = BLOOD_COMPARISON if candidate else "NA"
        r["comparison_fraction"] = comparator_value(candidate) if candidate else "NA"
        r["comparison_source"] = str(PAPER / candidate.get("comparison_source_table", BLOOD_DISPLAY.get("comparison_source", BLOOD_UPDATE / "patient_projections.tsv"))) if candidate else "NA"
        r["accuracy_validated"] = False
    write_tsv(ROOT / "source_data/figure4_displayed_compositions.tsv", shown)
    write_tsv(ROOT / "source_data/figure4_methylation_landscape.tsv", maprows)
    export_supplementary_csv(
        shown, maprows, inventory, depth, labels, specs, blood, cns, cns_rows, donors, tests, diagnoses, all_targets
    )
    caption = caption_text(separator).replace(
        "A. Figure 4 uses", f"A. {len(emb)} of {len({r['sample'] for r in routes})} bulk Oxford Nanopore libraries mapped using 5mC + 5hmC at covered CpGs. Figure 4 uses",
        1).replace("Interpretation. All clinical values", donor_panel.legend(all_comparison) + "\n\nInterpretation. All clinical values", 1)
    if note := cohorts.reference_refit.caption():
        caption += "\n" + note + "\n"
    (ROOT / "legends/Figure_4_caption.txt").write_text(caption)
    reference_root = Path(CALLSET["decision"]["reference_benchmark_root"]) if CALLSET["selected"] else ROOT / "reference_refinement"
    reference_report = (reference_root / "RESULTS.txt").relative_to(ROOT).as_posix()
    (ROOT / "index.html").write_text(
        '<!doctype html><html lang="en"><meta charset="utf-8"><title>Figure 4</title><style>body{font:17px system-ui;max-width:1450px;margin:30px auto;padding:20px;color:#000}img{max-width:100%}p{line-height:1.5}</style><h1>Figure 4 · methylation landscape and cell projections</h1><p><a href="Figure_4.pdf">PDF</a> · <a href="Figure_4.svg">SVG</a> · <a href="../Supp3/Supplementary_Figure_3.pdf">Supplementary Figure 3 · inputs, training and benchmark results</a> · <a href="../Fig5/Figure_5.pdf">Figure 5 · native modification calls</a> · <a href="Supplementary_Table_Figure_4.csv">Supplementary table (CSV, all panels)</a> · <a href="'
        + html.escape(reference_report, quote=True)
        + '">Reference-refinement results</a> · <a href="Supplementary_Table_Figure_4_calling.csv">Calling and classifier changes</a> · <a href="source_data/figure4_methylation_landscape.tsv">Methylation landscape source data</a> · <a href="blood_menet/retrained_20261123/figures/training_and_confusion_matrices.pdf">Completed training and confusion matrices</a> · <a href="blood_menet/retrained_20261123/source_data/method_comparison.tsv">Earlier blood-model comparison</a> · <a href="../Supplementary_Tables/Supp_Table9.csv">Strategy benchmark values (Supplementary Table 9)</a></p><img src="Figure_4.png" alt="Methylation landscape, cohort-selected broad lineages, and fine blood and CNS projections, and ALL versus control donor comparisons"><h2>Figure legend</h2>'
        + "".join("<p>" + html.escape(x) + "</p>" for x in caption.split("\n\n"))
        + "</html>"
    )
    page = ROOT / "index.html"
    links = (' · <a href="../Supplementary_Tables/Supp_Table4.csv">Cell fractions, donor comparisons and CpG effects (Supplementary Table 4)</a> · <a href="source_data/all_vs_controls_cpg_influence.tsv">ALL CpG deletion effects and genes</a> · <a href="source_data/all_vs_controls_cell_type_tests.tsv">All 17 ALL-versus-control tests and raw p-values</a>'
             ' · <a href="cns_fine/source_data/tian_projections.tsv">Tian estimates and matched NNLS fractions</a>'
             ' · <a href="cns_fine/source_data/clinical_projections.tsv">Fine CNS estimates and read-bootstrap intervals</a>'
             ' · <a href="constrained_benchmark/method_scores.tsv">Constrained method benchmark scores</a>'
             ' · <a href="read_attention/source_data/blood_ensemble_scores.tsv">Nine ensemble comparisons</a>'
             ' · <a href="blood_strategies/adult_bulk_vae/README.txt">Adult blood references and bulk VAE comparison</a>')
    body = page.read_text().replace('</p><img', links + '</p><img', 1)
    body = body.replace('blood_menet/retrained_20261123/figures/training_and_confusion_matrices.pdf','read_attention/source_data/training_history.tsv').replace('Completed training and confusion matrices','Training curves')
    body = body.replace('blood_menet/retrained_20261123/source_data/method_comparison.tsv','read_attention/source_data/decision.json').replace('Current model comparison','Automatic cohort selection')
    page.write_text(body)
    inputs = [cohorts.DATA/'cohort_assignments.tsv', cohorts.BRAIN/'tian_projections.tsv',
              cohorts.BRAIN/'clinical_projections.tsv', BLOOD_UPDATE / "patient_projections.tsv"]
    embedding = [
        SOURCES["embedding"],
        SOURCES["embedding_overlap"],
        SOURCES["embedding_sensitivity"],
        SOURCES["library_inventory"],
        SOURCES["sample_context"],
    ]
    write_json(
        ROOT / "provenance/rendering.json",
        dict(
            completed_at=now(),
            script=stamp(__file__),
            mode="cohort_selected_cell_type_projections",
            methylation_callset=CALLSET,
            source_selector=stamp(ROOT / "scripts/publication_sources.py"),
            heldout_method_comparison=[stamp(ROOT / "read_attention/source_data" / name)
                                       for name in ("decision.json", "performance.tsv")],
            panel_methods={
                "A": "t-SNE on shared observed methylation",
                "B": BLOOD_METHOD + " totals over the 17 blood reference states",
                "C": BLOOD_DISPLAY["panel_c_description"],
                "D": DECISION["CNS"] + " totals over the seven Tian reference types",
                "E": DECISION["CNS"] + " on seven Tian reference types",
                "F": DECISION["CNS"] + " on 38 Zhou single-nucleus reference states",
                "G": "ALL versus peripheral-blood controls, cell types ordered by increasing raw P from two-sided unpaired Student tests",
            },
            blood_broad_method=BLOOD_METHOD,
            cohort_selection=DECISION,
            blood_broad_fine_same_prediction=True,
            blood_method_selection=BLOOD_DISPLAY["panel_c_description"],
            blood_update=stamp(ROOT / "provenance/blood_model_display.json"),
            blood_model_display_status="selected_reference_fractions",
            blood_reference_projections_displayed=True,
            blood_model_validation=stamp(ROOT / "blood_menet/validation.json"),
            blood_focused_model_promoted=BLOOD_PROMOTED,
            shared_cpg_predictions_used=False,
            nanomix_gates_menet=False,
            hmm_used_for_figure4=False,
            joint_adaptation_used_for_figure4=False,
            all_comparison_targets=all_targets,
            donor_diagnosis_colors={k:donor_panel.DONOR_COLORS[k] for k in donor_panel.diagnosis_counts(all_donors,diagnoses)},
            donor_diagnosis_counts={"G":dict(donor_panel.diagnosis_counts(all_donors,diagnoses))},
            embedding_scope="Blood/marrow and CNS libraries; no cell-fraction estimation",
            broad_orientation="vertical",
            fine_geometry="cell_minibars_with_native_parent_background",
            cell_title_colors=True,
            joint_model_promoted=False,
            style_reference="Fig1/Fig2; MARLIN Figure 1a layout adapted to measured cohort",
            canvas_inches=fig.get_size_inches().tolist(),
            cns_subtype_axes_bounds=subtype_bounds,
            cns_subtype_analysis=stamp(cns_panel.BASE / "validation.json"),
            png_dpi=300,
            typography=STYLE,
            map_label_weight="bold",
            map_label_color="same as clinical dot",
            embedding_axes_bounds=cns_panel.upper_bounds([0.205, 0.790, 0.610, 0.156], donor_height, row_extension),
            tsne_separator=separator,
            composition_axes_bounds=bounds,
            clipped_text=outside,
            nonblack_text=nonblack,
            text_color="black",
            solid_fills=True,
            displayed_segments=shown,
            embedding_points=maprows,
            plotted_specimen_counts=dict(specs),
            embedding_glyph="plain circle",
            embedding_panels=1,
            depth_columns=["B", "D"],
            depth_label_weight="bold",
            depth_label_color="black",
            depth_source=stamp(SOURCES["depth"]),
            depth_provenance=stamp(SOURCES["depth_provenance"]),
            sample_order=blood + cns,
            footnotes_in_figure=False,
            blood_axis_sample_label_weight="normal",
            blood_fine_block_order=[
                "B",
                "NK",
                "Erythroid",
                "Megakaryocyte",
                "T",
                "Myeloid",
                "Progenitor",
            ],
            blood_fine_dashed_broad_outlines=False,
            comparison_source=stamp(ROOT / "source_data/menet_comparison.tsv"),
            comparison_provenance=stamp(ROOT / "provenance/menet_comparison.json"),
            shared_lineage_source=stamp(
                ROOT / "source_data/menet_shared_lineage_downsampling.tsv"
            ),
            menet_detail_displayed=False,
            matched_clinical_points=len(CLINICAL_POINTS),
            retrained_menet_inspired_comparator_displayed=False,
            neural_weighted_nnls_comparator_displayed=False,
            autoencoder_selected_nnls_displayed=BLOOD_DISPLAY.get("kind") == "supervised_autoencoder_selected_nnls_v1",
            cohort_selection_displayed=True,
            menet_display_status="published39_retained_in_source_tables",
            CNS_detail_source=cohorts.LABELS[DECISION["CNS"]] + " fit to seven Tian cell types, aggregated in D",
            composition_sources=[stamp(p) for p in inputs]
            + [stamp(BLOOD_UPDATE / "cell_palette.tsv"), stamp(cns_panel.__file__), stamp(SPECIMEN_RECORD), stamp(donor_panel.__file__), stamp(ROOT / "scripts/blood_cpg_influence.py"), stamp(donor_panel.REGISTRY)],
            embedding_sources=[stamp(p) for p in embedding],
            legend=stamp(ROOT / "legends/Figure_4_caption.txt"),
            outputs=[stamp(ROOT / f"Figure_4.{ext}") for ext in ["pdf", "svg", "png"]]
            + [
                stamp(ROOT / "source_data" / n)
                for n in [
                    "figure4_displayed_compositions.tsv",
                    "figure4_methylation_landscape.tsv",
                ]
            ]
            + [stamp(p) for p in (ROOT / "Supplementary_Table_Figure_4.csv", donor_panel.DONORS, donor_panel.RESULTS, donor_panel.INFLUENCE, donor_panel.INFLUENCE_RECEIPT,
                                  donor_panel.ALL_TYPES, donor_panel.DETAIL, donor_panel.ALL_DONORS, donor_panel.ALL_TESTS, donor_panel.ALL_SENSITIVITY, donor_panel.ALL_INFLUENCE,donor_panel.ALL_RECEIPT)],
        ),
    )
    print(
        "Created Figure 4 with EB50 composition, separate B-lineage scores and CNS estimates",
        flush=True,
    )


def level_is_broad(r):
    return r["level"] == "broad"


def export_supplementary_csv(
    shown, maprows, inventory, depth, labels, specs, blood, cns, cns_rows, donors, tests, diagnoses, all_targets
):
    meta = {r["sample"]: r for r in inventory}
    contexts = {
        r["sample"]: r for r in read_tsv(ANNOTATED["sample_context"])
    }
    tian = {(r["sample"], r["subtype"]): r for r in read_tsv(cohorts.BRAIN/"tian_projections.tsv")}
    rows = []
    fields = [
        "axis_maximum_percent",
        "displayed_percent",
        "native_parent_fraction",
        "within_native_parent_percent",
        "plot_geometry",
        "sample_index",
        "panel",
        "record_type",
        "sample",
        "library_id",
        "original_modbam",
        "analysis_modbam",
        "methylation_caller",
        "callset_selection_manifest",
        "domain",
        "specimen",
        "source_specimen_compartment",
        "clinical_diagnosis",
        "classifier",
        "methylation_class",
        "methylation_class_score",
        "covered_classifier_probes",
        "method",
        "reference",
        "component",
        "broad_lineage",
        "fraction",
        "percent",
        "bar_row",
        "segment_start_percent",
        "segment_end_percent",
        "broad_block_start_percent",
        "broad_block_end_percent",
        "x",
        "y",
        "observed_methylation_regions",
        "mean_observed_methylation",
        "mean_ONT_depth_x",
        "displayed_depth_label",
        "specimen_library_count",
        "color",
        "display_status",
        "source_table",
        "source_reference_labels",
        "interpretation",
    ]

    def base(sid, panel, kind):
        m = meta[sid]
        c = contexts[sid]
        d = depth[sid]
        return dict(
            panel=panel,
            record_type=kind,
            sample=sid,
            library_id=m["library_id"],
            original_modbam=m.get('original_modbam',m['bam']),
            analysis_modbam=m.get('analysis_modbam',m['bam']),
            methylation_caller=m.get('analysis_caller','original_native'),
            callset_selection_manifest='Fig4/cpg_calling/inputs/publication_selection.json' if CALLSET['selected'] else 'NA',
            domain=m["domain"],
            specimen=figure_specimen(m),
            source_specimen_compartment=m["specimen_compartment"],
            clinical_diagnosis=m["clinical_diagnosis"],
            classifier=c["classifier"],
            methylation_class=c["top_class"],
            methylation_class_score=c["top_score"],
            covered_classifier_probes=c["covered_probes"],
            mean_ONT_depth_x=d["mean_depth_x"],
            displayed_depth_label=d["depth_label"],
            display_status="displayed",
        )

    for r in maprows:
        row = base(r["sample"], "A", "embedding_point")
        row.update(
            method="t-SNE on shared observed methylation regions",
            reference="70339 MEnet regions; no imputation",
            component=r["display_group"],
            x=r["x"],
            y=r["y"],
            observed_methylation_regions=r["observed_regions"],
            mean_observed_methylation=r["mean_observed_beta"],
            color=r["color"],
            source_table=str(SOURCES["embedding"].relative_to(PAPER)),
            interpretation="One bulk library per point; clinical annotations do not enter embedding",
        )
        rows.append(row)
    for name, count in specs.items():
        rows.append(
            dict(
                panel="A",
                record_type="specimen_count", color=SPECIMEN_BAR_COLOR,
                component=name,
                specimen_library_count=count,
                source_table=str(SOURCES["library_inventory"].relative_to(PAPER)),
                display_status="displayed",
                interpretation=f"Counts among the {len(maprows)} embedded libraries",
            )
        )
    for r in shown:
        sid = r["sample"]
        names = blood if r["domain"] == "blood" else cns
        panel = {
            ("blood", "broad"): "B",
            ("blood", "fine"): "C",
            ("CNS", "broad"): "D",
            ("CNS", "fine"): "E",
        }[r["domain"], r["level"]]
        row = base(sid, panel, "composition_segment")
        peers = [
            v
            for v in shown
            if v["sample"] == sid
            and v["level"] == r["level"]
            and v["parent"] == r["parent"]
        ]
        start = min(v["left"] for v in peers)
        end = max(v["left"] + v["fraction"] for v in peers)
        row.update(
            axis_maximum_percent=r["axis_maximum_percent"],
            displayed_percent=r["displayed_percent"],
            native_parent_fraction=r["parent_fraction"],
            within_native_parent_percent=r["within_parent_percent"],
            plot_geometry=r["plot_geometry"],
            sample_index=names.index(sid) + 1,
            method=r["method"],
            reference=r["atlas"],
            component=r["cell_type"],
            broad_lineage=r["parent"],
            fraction=r["fraction"],
            percent=100 * r["fraction"],
            bar_row=names.index(sid) + 1,
            segment_start_percent=100 * r["left"],
            segment_end_percent=100 * (r["left"] + r["fraction"]),
            broad_block_start_percent=100 * start if level_is_broad(r) else "NA",
            broad_block_end_percent=100 * end if level_is_broad(r) else "NA",
            color=r["color"],
            source_reference_labels=(
                ";".join(x["cell_type"] for x in BLOOD_PALETTE if x["broad_lineage"]==r["parent"]) if panel=="B" else
                ";".join(c for c,parent in CNS_PARENT.items() if parent==r["parent"]) if panel=="D" else r["cell_type"]),
            source_table=str(((BLOOD_UPDATE/"patient_projections.tsv") if panel in ("B","C") else
                              cohorts.BRAIN/"tian_projections.tsv").relative_to(PAPER)),
            interpretation="Conditional normal-reference DNA fraction",
        )
        if panel in ("D","E"):
            members = [c for c,parent in CNS_PARENT.items() if parent==r["parent"]] if panel=="D" else [r["cell_type"]]
            if panel == "E":
                projection = tian[sid, r["cell_type"]]
                row.update(lower90=projection["lower90"], upper90=projection["upper90"])
            if all(tian[sid,cell]["depth_nnls_fraction"] for cell in members):
                baseline = sum(float(tian[sid,cell]["depth_nnls_fraction"]) for cell in members)
                row.update(depth_nnls_fraction=baseline,shift_from_depth_nnls_pp=100*(r["fraction"]-baseline))
        row.update(accuracy_validated=False,denominator=("sum over 17 normal blood reference states" if panel in ("B","C") else "sum over seven Tian CNS references"))
        if panel == "C":
            candidate = BLOOD_RESULTS[sid, r["cell_type"]]
            row.update(display_status=("development gates passed; clinical fractions unvalidated" if BLOOD_PROMOTED else "exploratory; accuracy gates not passed"),
                       denominator=candidate["denominator"],
                       encoder_fraction=candidate.get("encoder_fraction","NA"), bayesian_fraction=candidate.get("bayesian_fraction","NA"),
                       consensus_fraction=candidate.get("consensus_fraction","NA"),
                       marker_nnls_fraction=candidate.get("marker_nnls_fraction","NA"),adult_vae_fraction=candidate.get("adult_vae_fraction","NA"),coverage_scope=candidate.get("coverage_scope","fitted reference panel"),
                       observed_regions_min=candidate["observed_regions_min"],
                       observed_CpGs_min=candidate["observed_CpGs_min"],
                       accuracy_validated=False,
                       reference_fit_min=candidate["nnls_reference_fit_min"],
                       reference_fit_max=candidate["nnls_reference_fit_max"],
                       range_type=BLOOD_DISPLAY.get("bar_range_type", "reference-fit range, not a confidence interval; not drawn"),
                       interpretation=r["interpretation"])
        rows.append(row)
        if panel == "C":
            point = row.copy()
            point.update(record_type="comparison_point", method=BLOOD_COMPARISON,
                         encoder_fraction="NA",bayesian_fraction="NA",consensus_fraction="NA",marker_nnls_fraction="NA",adult_vae_fraction="NA",coverage_scope="historical matched NNLS reference panel",
                         reference=BLOOD_DISPLAY.get("comparison_reference", row["reference"]),
                         source_table=candidate.get("comparison_source_table",BLOOD_DISPLAY.get("comparison_source", row["source_table"])),
                         display_status=BLOOD_DISPLAY.get("comparison_status", row["display_status"]),
                         observed_regions_min=candidate.get("comparison_observed_regions_min", row["observed_regions_min"]),
                         observed_CpGs_min=candidate.get("comparison_observed_CpGs_min", row["observed_CpGs_min"]),
                         fraction=r["comparison_fraction"], percent=100*r["comparison_fraction"],
                         displayed_percent=100*r["comparison_fraction"],
                         plot_geometry="black_point", color="#000000",
                         native_parent_fraction="NA", within_native_parent_percent="NA",
                         segment_start_percent="NA", segment_end_percent="NA",
                         reference_fit_min=candidate.get("comparison_fit_min", candidate.get("neural_seed_min")),
                         reference_fit_max=candidate.get("comparison_fit_max", candidate.get("neural_seed_max")),
                         range_type=BLOOD_DISPLAY.get("comparison_range_type", "neural seed range, not a confidence interval; not drawn"))
            rows.append(point)
    for sid in sorted(set(meta)-{r['sample'] for r in maprows}):
        row=base(sid,'A','unavailable_estimate')
        row.update(fraction='NA',percent='NA',x='NA',y='NA',display_status='not embedded',
                   source_table=str(SOURCES['embedding'].relative_to(PAPER)),interpretation='Insufficient overlap')
        rows.append(row)
    missing=set(cns)-{r['sample'] for r in shown if r['domain']=='CNS'}
    for sid in sorted(missing):
        for panel,cell in [('D',None)]+[('E',c) for c in CNS_LABELS]:
            row=base(sid,panel,'unavailable_estimate')
            row.update(component=cell or 'NA',broad_lineage=CNS_PARENT[cell] if cell else 'NA',fraction='NA',percent='NA',
                       sample_index=cns.index(sid)+1,method=DECISION['CNS'],reference='Tian7',
                       plot_geometry='cell_minibar_with_native_parent_background' if cell else 'vertical_stack',
                       display_status='NA marker in cell mini-plot' if cell else 'gray NA placeholder',
                       source_table='Fig4/cns_fine/source_data/tian_projections.tsv',interpretation='Insufficient coverage')
            rows.append(row)
    for item in cns_rows:
        sid = item["sample"]
        ok = item["assessable"] == "True"
        row = base(sid,"F","cns_subtype_projection")
        row.update(component=item["cell_type"], reference_subtype_id=item["subtype"], sample_index=cns.index(sid)+1,
                   fraction=item["fraction"] if ok else "NA", percent=100*float(item["fraction"]) if ok else "NA",
                   depth_nnls_fraction=item["depth_nnls_fraction"] or "NA", shift_from_depth_nnls_pp=item["shift_from_depth_nnls_pp"] or "NA",
                   lower90=item["lower90"] if ok else "NA", upper90=item["upper90"] if ok else "NA",
                   observed_CpGs_min=item["observed_cpgs"], informative_reads=item["informative_reads"], confident_calls=item["confident_calls"],
                   within_atlas_p90_absolute_error=item["within_atlas_p90_absolute_error"] if ok else "NA",
                   positive_recovery_p90_error=item["positive_recovery_p90_error"] if ok else "NA", numerically_stable=item["numerically_stable"],
                   plot_geometry="reference_state_heatmap",display_status="displayed" if ok else "insufficient coverage",
                   accuracy_validated="False", reference="Zhou single-nucleus CNS 38",method=item["method"],
                   denominator="sum over 38 normal Zhou CNS states", source_table="Fig4/cns_fine/source_data/clinical_projections.tsv",
                   range_type="whole-read bootstrap 90% interval conditional on the reference" if ok else "NA")
        rows.append(row)
    positions = {cell: i for i,cell in enumerate(all_targets,1)}
    for donor in donors.itertuples(index=False):
        row = base(donor.sample, "", "donor_fraction")
        row["display_status"] = "Supplementary Table 4"
        row.update(component=donor.cell_type, fraction=donor.percent/100, percent=donor.percent,
                   comparison_group=donor.group, color=donor_panel.DONOR_COLORS[diagnoses[donor.sample]],
                   method=DECISION["blood"], reference="Blood17",
                   source_table=str(donor_panel.DONORS.relative_to(PAPER)))
        rows.append(row)
    for cell, stats in tests.iterrows():
        rows.append(dict(panel="", display_status="Supplementary Table 4", record_type="unpaired_donor_test", component=cell, specimen="Blood",
                         method="Two-sided pooled-variance Student t-test", reference="Blood17",
                         source_table=str(donor_panel.RESULTS.relative_to(PAPER)), **stats.to_dict()))
    for site in read_tsv(donor_panel.INFLUENCE):
        rows.append(dict(panel="", display_status="Source data", record_type="cpg_ablation", component="Monocyte", method=DECISION["blood"],
                         source_table=str(donor_panel.INFLUENCE.relative_to(PAPER)), **site))
    for donor in read_tsv(donor_panel.ALL_DONORS):
        position = positions.get(donor["cell_type"])
        row=base(donor["sample"],"G" if position else "","all_donor_fraction")
        row.update(plot_order=position, display_status="displayed" if position else "Supplementary Table 4")
        row.update(component=donor["cell_type"],fraction=float(donor["percent"])/100,percent=donor["percent"],
                   comparison_group=donor["group"],color=donor_panel.DONOR_COLORS[diagnoses[donor["sample"]]],
                   comparison_specimen_compartment=donor["specimen_compartment"],method=DECISION["blood"],
                   reference="Blood17",source_table=str(donor_panel.ALL_DONORS.relative_to(PAPER)))
        rows.append(row)
    for table,kind in [(donor_panel.ALL_TESTS,"all_unpaired_test"),(donor_panel.ALL_SENSITIVITY,"all_peripheral_blood_sensitivity")]:
        for result in read_tsv(table):
            result=dict(result);cell=result.pop("cell_type")
            position = positions.get(cell) if table==donor_panel.ALL_TESTS else None
            rows.append(dict(panel="G" if position else "",plot_order=position,
                             display_status="displayed" if position else "Supplementary Table 4",
                             record_type=kind,component=cell,method="Two-sided pooled-variance Student t-test",
                             source_table=str(table.relative_to(PAPER)),**result))
    for result in read_tsv(donor_panel.ALL_INFLUENCE):
        result=dict(result);cell=result.pop("cell_type")
        rows.append(dict(panel="G",plot_order=positions[cell],display_status="Source data",record_type="all_cpg_ablation",component=cell,method=DECISION["blood"],
                         source_table=str(donor_panel.ALL_INFLUENCE.relative_to(PAPER)),**result))
    fields+=["plot_order","comparison_specimen_compartment","all_donors","all_n","all_mean_pct","all_sd_pct"]
    fields += list(read_tsv(donor_panel.INFLUENCE)[0])
    fields += ["comparison_group", *tests.columns]
    fields += ["depth_nnls_fraction","shift_from_depth_nnls_pp","reference_subtype_id","lower90","upper90","informative_reads","confident_calls","within_atlas_p90_absolute_error","positive_recovery_p90_error","numerically_stable"]
    fields += ["encoder_fraction","bayesian_fraction","marker_nnls_fraction","adult_vae_fraction","consensus_fraction","coverage_scope"]
    fields += ["denominator", "observed_regions_min", "observed_CpGs_min", "accuracy_validated",
               "reference_fit_min", "reference_fit_max", "range_type"]
    with (ROOT / "Supplementary_Table_Figure_4.csv").open(
        "w", encoding="utf-8-sig", newline=""
    ) as f:
        w = csv.DictWriter(f, fieldnames=fields, restval="NA")
        w.writeheader()
        w.writerows(rows)


def caption_text(separator=None):
    context = {r["sample"]: r for r in read_tsv(ANNOTATED["sample_context"])}
    onco = context["LocalStudy6f449086d666035d"]
    overlap = min(int(r["shared_regions"]) for r in read_tsv(SOURCES["embedding_overlap"]))
    angle = separator["degrees_from_vertical"] if separator else 15
    if BLOOD_DISPLAY.get('kind')=='supervised_autoencoder_selected_nnls_v1':
        from autoencoder_nnls_publication import caption_updates
        return '\n\n'.join(caption_updates(BLOOD_DISPLAY).values())+'\nIn panel C, gray bars sum the fitted cell types within each lineage. Panel B gives the separate Nanomix lineage estimates.\n'
    clinical = cohorts.LABELS[DECISION["blood"]]
    brain = cohorts.LABELS[DECISION["CNS"]]
    comparison_note = ""
    if DECISION["CNS"] != "NNLS_depth":
        paired = [r for r in read_tsv(cohorts.BRAIN/"tian_projections.tsv") if r["shift_from_depth_nnls_pp"]]
        if paired:
            cell = max(paired, key=lambda r: abs(float(r["shift_from_depth_nnls_pp"])))
            comparison_note = (f" The source table gives paired depth-weighted NNLS estimates. The largest Tian shift was for "
                               f"{CNS_LABELS[cell['subtype']].lower()} in {cell['sample']}, from "
                               f"{100*float(cell['depth_nnls_fraction']):.1f}% with NNLS to {100*float(cell['fraction']):.1f}% "
                               f"with the selected fit ({cell['observed_cpgs']} covered CpGs).")
    fit_constraint = ("The quadratic program requires nonnegative fractions that sum to 100% during fitting. Each squared residual is weighted by CpG depth capped at 20." if DECISION["CNS"] == "QP_simplex" else "The nonnegative coefficients are normalized to sum to 100% after fitting.")
    scope = read_tsv(cohorts.DATA/'cohort_assignments.tsv')
    plotted_libraries = len(read_tsv(SOURCES['embedding']))
    totals = collections.Counter(r['atlas'] for r in scope)
    eligible = {p:sum(r['atlas']==p and r['assessable']=='True' for r in scope) for p in ('Blood17','Tian7','Zhou38')}
    external = next(r for r in read_tsv(cohorts.DATA/'performance.tsv') if r['panel']=='Blood · 17 states'
                    and r['partition']=='GSE35069_independent_study' and r['method']==DECISION['blood'])
    details = cohorts.weight_description(DECISION)
    overlay = (f"Blue dots show {len(CLINICAL_POINTS)} verified clinical estimates matched by specimen, date, cell type and denominator."
               if CLINICAL_POINTS else "No clinical percentage matched the specimen, date, cell type and DNA denominator for an independent comparison.")
    paragraphs = [
        "Figure 4. The methylation landscape and cohort-specific cell-type projections.",
        f"A. Figure 4 uses regional or site-level counts of modified and covered CpGs from bulk patient reads. Supplementary Figure 3A and D describe the sorted blood-cell methylomes and the two brain atlases. Each circle represents one bulk ONT library. The {plotted_libraries} eligible libraries share one t-SNE of Pearson distances on jointly observed regions drawn from 70,339 MEnet regions (minimum pairwise overlap {overlap}, required overlap 100). The distances exclude imputed features, diagnoses and fractions. Perplexity is 5 and the seed is 20261117. A dashed visual guide crosses the midpoint between the two domain medians at {angle:.1f} degrees from vertical. The axes are the first and second t-distributed stochastic neighbor embedding (t-SNE) dimensions. Labels identify libraries and colors indicate clinical groups. The specimen bars group marrow and mixed blood/marrow samples under “Bone marrow”. LocalStudyba5a4ba21eee0c65 and LocalStudy65df3fbdd81bd81a are blood specimens. LocalStudya2d6a6a8276176f8 is investigator-confirmed CNS tumor tissue and appears in D–F. The source table preserves the original specimen descriptions. LocalStudy0d60789243b80253 has no available modBAM. LocalStudy64b2f616913a1491 and LocalStudyedcb7f25ddedac4a are separate libraries from the same registry patient.",
        f"B and C. Of {totals['Blood17']} libraries in the blood cohort, {eligible['Blood17']} have sufficient coverage for {clinical} to estimate the distribution of DNA across 17 normal blood and bone marrow reference states. {details.strip()} B sums the estimates in C into seven lineages. Samples are ordered by their dominant displayed lineage and then by its contribution. In C and E, gray bars show the parent lineage total and colored bars show the individual cell-type estimate. Black dots in C show the non-negative least squares (NNLS) estimate on the same denominator. {overlay} The source table lists the four component estimates, the original 50:50 consensus and the historical reference-fit ranges. Coverage for the selected blood model describes the measured input before method-specific feature selection.",
        f"Blood estimates. EB50, the equal-weight average of ED and Bayesian read mixture, met the mixture benchmark criteria. Supplementary Table 4 compares B-lineage scores separately. The retrospective comparison cannot validate fraction accuracy. EB50 achieved macro F1 {float(external['macro_f1']):.3f} at a 5% presence threshold and mean total-variation error {float(external['mean_TV_pp']):.2f} percentage points on GSE35069. The independent study contributed to model selection. Supplementary Figure 3 also reports pooled folds and previously unseen donors from GSE184269.",
        f"D and E. {brain} fits the seven Tian cell-type profiles to measured CpG modification fractions. {fit_constraint} D groups the estimates in E into four lineages. E retains the seven-type denominator. {eligible['Tian7']} of {totals['Tian7']} CNS libraries pass the evidence requirements.{comparison_note}",
        f"F. {brain} also fits 38 Zhou single-nucleus CNS reference states (GSE326618) using 6,000 GRCh38 CpGs. {eligible['Zhou38']} of {totals['Zhou38']} CNS libraries pass the requirements of at least 100 informative reads, 50 observed CpGs, 200 confident calls and full contrast rank. The pale-to-Turbo scale starts near white at 0%, passes through blue and cyan at low fractions, and reaches red at 100%. Each assessable box shows its conditional reference DNA percentage rounded to the nearest tenth. Positive values below 0.1% appear as <0.1%. Gray rows indicate insufficient coverage. An upper-right dot marks a 90% whole-read bootstrap interval wider than 30 percentage points or a 90th-percentile error above 20 points across the 28 simulated mixtures containing that state. Recovery uses the same atlas and coverage mask. IT, ET and CT denote intratelencephalic, extratelencephalic and corticothalamic neurons. OPC denotes oligodendrocyte progenitor.",
        f"Interpretation. All clinical values estimate allocation within the stated normal references. Matched measurements of cell composition, purity and blast burden were insufficient for quantitative validation. Malignant methylation and missing cell states can shift those allocations. LocalStudy6f449086d666035d has clinical AML and MARLIN top class {onco['top_class']} (score {float(onco['top_score']):.3f}, {int(onco['covered_probes']):,} covered probes). This score measures class confidence. LocalLocal2a9e7f04d339fba9 is an investigator-confirmed AML bone marrow sample.",
        "Sequencing depth. The labels above B and D give mean autosomal ONT sequencing depth from the same analysis modBAMs to three significant digits. Depth counts primary MAPQ ≥20 aligned M/=/X bases over hg38 chromosomes 1–22, excluding duplicates and QC-failed reads. Modification measurements use the accepted eight SUP5.2/CpGv2 recalls and eleven original libraries, with mapping and base quality ≥20 and modification confidence 0.8. DNA projections combine 5mC and 5hmC to match reference chemistry. Supplementary Table 4 provides the map, clinical projections, donor comparisons and leading CpG effects."
    ]
    if CALLSET.get('clinical_additions'):
        paragraphs.append('November sequencing. Reads from both acquisitions were pooled by barcode for four CNS tumors, one bone marrow specimen and three normal peripheral-blood donors. LocalStudyd4d18d1dae85e9f0 (C3) has acute lymphoblastic leukemia (ALL). Its bone marrow specimen contributes to the blood-lineage estimates in B–C. The LocalStudyd4d18d1dae85e9f0 donor is included in the ALL comparison in panel G. All eight libraries received SUP5.2/CpGv2 calls. The registry supplies the diagnoses independently of the estimated cell fractions.')
    return "\n\n".join(paragraphs)+"\n"


if __name__ == "__main__":
    import subprocess
    render()
    subprocess.run(["bash", str(PAPER / "run_settings/paper_figures/export.sh"), "Fig4"], check=True)
