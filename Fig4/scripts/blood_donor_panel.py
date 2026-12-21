"""Donor-level comparisons of Figure 4 peripheral blood estimates."""
import json
from collections import Counter
from pathlib import Path
import subprocess
import sys
import tempfile
import textwrap
import numpy as np
import pandas as pd
from scipy import stats
import matplotlib.pyplot as plt
from matplotlib.colors import to_rgb
from matplotlib.lines import Line2D

from common import PAPER, ROOT

REGISTRY = PAPER / "metadata/patient_metadata.csv"
RESULTS = ROOT / "source_data/peripheral_blood_cell_type_tests.tsv"
DONORS = ROOT / "source_data/peripheral_blood_donor_fractions.tsv"
DETAIL = PAPER / "dossiers/reports/EB50_peripheral_blood_monocyte_comparison.pdf"
ALL_TYPES = PAPER / "dossiers/reports/peripheral_blood_all_cell_types.pdf"
INFLUENCE = ROOT / "source_data/peripheral_blood_cpg_influence.tsv"
INFLUENCE_RECEIPT = ROOT / "provenance/peripheral_blood_cpg_influence.json"
ALL_DONORS = ROOT / "source_data/all_vs_controls_donor_fractions.tsv"
ALL_TESTS = ROOT / "source_data/all_vs_controls_cell_type_tests.tsv"
ALL_SENSITIVITY = ROOT / "source_data/all_vs_controls_peripheral_blood_sensitivity.tsv"
ALL_INFLUENCE = ROOT / "source_data/all_vs_controls_cpg_influence.tsv"
ALL_RECEIPT = ROOT / "provenance/all_vs_controls_cpg_influence.json"
GROUPS = ("control", "leukemia")
SPECIMEN_MARKERS = {"Peripheral blood":"o", "Peripheral blood / bone marrow":"D", "Bone marrow":"^"}

DONOR_COLORS = {"Control": "#007F73", "AML": "#CF5D36", "ALL": "#2876A8", "Other leukemia": "#876C87"}
DIAGNOSIS_LABELS = {"Non-oncological control": "Control", "Acute myeloid leukemia": "AML",
                    "Acute lymphoblastic leukemia": "ALL"}


def diagnosis_counts(donors, diagnoses):
    return Counter(diagnoses[sample] for sample in donors["sample"].unique())


def compare(groups, native, cell_types, case_group="leukemia"):
    registry = pd.read_csv(REGISTRY, usecols=["canonical_specimen_id", "RUT"], dtype=str, keep_default_na=False)
    records = registry.loc[registry.canonical_specimen_id.isin(groups)]
    keys = records.RUT.str.upper().str.replace(r"[^0-9K]", "", regex=True)
    intake = PAPER/"run_settings/ont_nov2026_pool/state/registry_update.json"
    if intake.exists():
        confirmed = set(json.loads(intake.read_text())["distinct_provisional_controls"])
        for i in records.index[keys.eq("") & records.canonical_specimen_id.isin(confirmed)]:
            sid=records.loc[i,"canonical_specimen_id"]
            if groups[sid]!="control":raise ValueError("Provisional donor identification applies only to normal controls")
            keys.loc[i]="investigator-confirmed:"+sid
    if (set(records.canonical_specimen_id) != set(groups) or len(records) != len(groups)
            or keys.eq("").any() or keys.duplicated().any()):
        raise ValueError("The unpaired comparison requires one verified independent donor per sample.")
    data = pd.DataFrame(native)
    data = data.loc[data.domain.eq("blood") & data["sample"].isin(groups), ["sample", "cell_type", "fraction"]].copy()
    data["group"] = data["sample"].map(groups)
    data["percent"] = 100 * data.pop("fraction")
    matrix = data.pivot(index="sample", columns="cell_type", values="percent").loc[sorted(groups), cell_types]
    if (not np.isfinite(matrix).all().all() or (matrix < 0).any().any()
            or not np.allclose(matrix.sum(axis=1), 100)):
        raise ValueError("Incomplete reference fractions in the donor comparison.")
    controls, cases = [matrix.loc[[s for s in matrix.index if groups[s] == group]] for group in ("control",case_group)]
    if min(len(cases), len(controls)) < 2:
        raise ValueError("At least two independent donors per group are needed for the unpaired test.")
    test = stats.ttest_ind(cases, controls, equal_var=True, alternative="two-sided")
    ci = test.confidence_interval(confidence_level=.95)
    summary = pd.DataFrame(dict(control_n=len(controls), leukemia_n=len(cases),
                                control_mean_pct=controls.mean(), control_sd_pct=controls.std(),
                                leukemia_mean_pct=cases.mean(), leukemia_sd_pct=cases.std(),
                                difference_pp=cases.mean()-controls.mean(), ci95_low_pp=ci.low, ci95_high_pp=ci.high,
                                t_statistic=test.statistic, df=len(cases)+len(controls)-2, raw_p_value=test.pvalue))
    if case_group!="leukemia":
        summary=summary.rename(columns=lambda name:name.replace("leukemia_",case_group.lower()+"_"))
    return data.sort_values(["group", "sample", "cell_type"]), summary


def comparison_targets(tests):
    """Show all raw P < 0.05, monocytes and the lowest-P additional cell type."""
    ranked = tests.sort_index().sort_values("raw_p_value", kind="stable").raw_p_value.dropna()
    selected = set(ranked.index[ranked.lt(.05)])
    selected.add("Monocyte")
    additional = ranked.index[~ranked.index.isin(selected)][:1]
    selected.update(additional)
    return [cell for cell in ranked.index if cell in selected]


def all_contrast(inventory, native, cell_types, peripheral_groups):
    cases={r["sample"]:r for r in inventory if r["domain"]=="blood" and r["analysis_role"]=="tumor"
           and "acute lymphoblastic leukemia" in r["clinical_diagnosis"].casefold()}
    controls={s:"control" for s,g in peripheral_groups.items() if g=="control"}
    membership={**controls,**dict.fromkeys(cases,"ALL")}
    donors,tests=compare(membership,native,cell_types,"ALL")
    compartment={**dict.fromkeys(controls,"Peripheral blood"),
                 **{s:r["specimen_compartment"] for s,r in cases.items()}}
    donors["specimen_compartment"]=donors["sample"].map(compartment)
    peripheral={s:g for s,g in membership.items() if compartment[s].casefold()=="peripheral blood"}
    _,sensitivity=compare(peripheral,native,cell_types,"ALL")
    targets=comparison_targets(tests)
    cpg_influence(donors,"ALL",targets)
    return donors,tests,sensitivity,targets


def p_label(p):
    return f"{p:.4f}" if np.isfinite(p) else "NA"


def swarm_offsets(heights, diameter):
    """Pack measured y values in print points, keeping the SD whisker clear at x=0."""
    gap = diameter * 1.16
    lane = diameter * .65
    placed = []
    offsets = np.zeros(len(heights))
    for k, idx in enumerate(np.argsort(heights, kind="stable")):
        y = heights[idx]
        nearby = [(x0, y0) for x0, y0 in placed if abs(y-y0) < gap]
        candidates = [-lane, lane]
        for x0, y0 in nearby:
            tangent = np.sqrt(max(0., gap**2 - (y-y0)**2))
            candidates.extend((x0-tangent, x0+tangent))
        side = -1 if k%2==0 else 1
        for x in sorted(candidates, key=lambda v:(abs(v), side*v)):
            if abs(x) >= lane-1e-7 and all(np.hypot(x-x0, y-y0) >= gap-1e-7 for x0,y0 in nearby):
                offsets[idx] = x
                placed.append((x,y))
                break
        else:
            raise ValueError("Could not place all donor symbols at their observed heights")
    return offsets


def group_bars(ax, donors, groups, dot_diameter, stem, diagnoses, *, outline=False):
    """Draw one group mean and SD. Band widths in a mixed bar give donor counts by diagnosis."""
    subsets = [donors.loc[donors.group.eq(group)].sort_values("sample") for group in groups]
    values = [rows.percent.to_numpy() for rows in subsets]
    means = [v.mean() for v in values]
    sds = [v.std(ddof=1) for v in values]
    highest = max(max(v.max(), mean+sd) for v,mean,sd in zip(values,means,sds))
    ax.set(xlim=(-.55,1.55), ylim=(0,1.11*highest if highest>0 else 1))
    ax.spines[["top","right"]].set_visible(False)
    ax.spines[["bottom","left"]].set_linewidth(1.65)
    ax.tick_params(width=1.35,length=3.6)
    # Axis coordinates are linear. Use physical distances so print and raster exports match.
    xscale = ax.bbox.width / ax.figure.dpi * 72 / np.ptp(ax.get_xlim())
    yscale = ax.bbox.height / ax.figure.dpi * 72 / np.ptp(ax.get_ylim())
    diameter = dot_diameter
    while True:
        offsets = [swarm_offsets(v*yscale,diameter) for v in values]
        span = max(np.abs(o).max() for o in offsets) + .5*diameter
        if span <= .46*xscale:
            break
        diameter *= min(.95,.46*xscale/span)
    for pos,(rows,mean,sd,xoffs) in enumerate(zip(subsets,means,sds,offsets)):
        group = groups[pos]
        width = .36
        left = pos - width / 2
        counts = diagnosis_counts(rows, diagnoses)
        for diagnosis, color in DONOR_COLORS.items():
            if diagnosis not in counts:
                continue
            band = width * counts[diagnosis] / len(rows)
            tint = .42 + .58 * np.array(to_rgb(color))
            patch = ax.bar(left,mean,width=band,align="edge",color=tint,edgecolor="none",linewidth=0,zorder=2)[0]
            patch.set_gid(f"{stem}-fill-{group}-{diagnosis.replace(' ', '-')}")
            left += band
        if outline:
            ax.bar(pos,mean,width=width,facecolor="none",edgecolor="black",lw=2.15,zorder=2.1)[0].set_gid(
                f"{stem}-mean-{group}")
        whisker=ax.errorbar(pos,mean,yerr=sd,fmt="none",ecolor="black",elinewidth=2.0,
                           capsize=4.4,capthick=2.0,zorder=3)
        whisker.lines[2][0].set_gid(f"{stem}-sd-{group}")
        for offset,row in zip(xoffs,rows.itertuples(),strict=True):
            marker=SPECIMEN_MARKERS[getattr(row,"specimen_compartment","Peripheral blood")]
            # The standard diamond path is sqrt(2) wider than the circle at the same scatter area.
            path_width=np.sqrt(2) if marker=="D" else 1.
            point=ax.scatter(pos+offset/xscale,row.percent,s=(diameter/path_width)**2,marker=marker,
                             facecolors=DONOR_COLORS[diagnoses[row.sample]],edgecolors="black",linewidths=.70,zorder=4,clip_on=False)
            point.set_gid(f"{stem}-donor-{row.sample}")


def donor_bars(ax, donors, size, diagnoses, dot_diameter=9.6, label_spacing=0):
    group_bars(ax,donors,GROUPS,dot_diameter,"g-monocyte",diagnoses,outline=True)
    for pos,(group,title) in enumerate(zip(GROUPS,("Controls","Leukemia"))):
        n=donors.group.eq(group).sum()
        ax.text(pos+(2*pos-1)*label_spacing,-.085,f"{title}\n(n = {n})",transform=ax.get_xaxis_transform(),
                ha="center",va="top",fontsize=size)
    ax.set_xticks([])
    ax.set_ylabel("Monocyte reference DNA (%)",fontsize=size)
    ax.tick_params(labelsize=size)


def cpg_influence(donors,case_group="leukemia",targets=("Monocyte",)):
    with tempfile.TemporaryDirectory(prefix="fig4-cpg-") as directory:
        source = Path(directory) / "donors.tsv"
        donors.to_csv(source, sep="\t", index=False)
        subprocess.run([sys.executable,str(Path(__file__).with_name("blood_cpg_influence.py")),str(source),"--case-group",case_group,"--targets",*targets], check=True)


def layout_height(targets):
    rows = (len(targets) + 6) // 7
    return .30 + 3.85 * rows


def draw(fig, title_size, all_comparison, diagnoses):
    donors, tests, _, targets = all_comparison
    height = fig.get_figheight()
    top = layout_height(targets)

    def label(x, y, text, size, gid=None, va="baseline", bold=True):
        return fig.text(x, y / height, text, fontsize=size, weight="bold" if bold else "normal",
                        gid=gid, va=va)

    label(.035, top-.12, "G  Acute lymphoblastic leukemia versus controls", title_size,
          gid="all-donor-heading", va="top")
    n = donors.groupby("group")["sample"].nunique()
    label(.035, top-.70,
          f"Estimated reference DNA (%)    ·    Patients ({n['ALL']}) + controls ({n['control']})", 15)
    handles = [Line2D([], [], ls="", marker=marker, mec="black", mfc="black",
                      ms=6.8 if marker=="D" else 8.4, label=name.replace("Peripheral blood / bone marrow","Blood / marrow"))
               for name, marker in SPECIMEN_MARKERS.items()]
    fig.legend(handles=handles, loc="upper right", bbox_to_anchor=(.985, (top-.42)/height),
               bbox_transform=fig.transFigure, ncol=3, frameon=False, fontsize=12,
               handlelength=1.1, handletextpad=.25, columnspacing=1.2)

    left, right = .035, .985
    for row, start in enumerate(range(0, len(targets), 7)):
        cells = targets[start:start+7]
        width = (right-left)/len(cells)
        bottom = top-3.08-row*3.85
        for column, cell in enumerate(cells):
            x = left+column*width
            slug = cell.replace(" ","-").replace("/","-")
            name = cell.replace("Naive","Naïve").replace(" cell","")
            label(x, bottom+2.03, name, 14, gid="all-label-"+slug)
            ax = fig.add_axes([x+.021, bottom/height, width-.045, 1.72/height])
            ax.set_gid("all-bars-"+slug)
            group_bars(ax, donors[donors.cell_type.eq(cell)], ("control","ALL"), 10.0, "g-"+slug, diagnoses)
            ax.set_xticks([0,1], ["Control","ALL"], fontsize=10.5)
            ax.tick_params(axis="y", labelsize=10)
            label(x+.003, bottom-.46, f"Raw p = {tests.loc[cell,'raw_p_value']:.5f}", 12, gid="all-p-"+slug)


def export_details(donors, summary, method_label, diagnoses):
    ALL_TYPES.parent.mkdir(parents=True, exist_ok=True)
    fig = plt.figure(figsize=(24.4, 5.02))
    fig.text(.02,.94,"Peripheral-blood leukemia versus controls",fontsize=20,weight="bold",va="top")
    fig.text(.55,.92,"Mean difference with 95% confidence interval",fontsize=15)
    finite=summary[["ci95_low_pp","ci95_high_pp"]].abs().max().max()
    limit=max(10.,10*np.ceil(finite/10))
    blocks=np.array_split(np.arange(len(summary)),2)
    for start,block in zip([.147,.637],blocks):
        ax=fig.add_axes([start,.14,.309,.68])
        rows=summary.iloc[block];ax.set_ylim(len(blocks[0])-.5,-.5);ax.set_xlim(-limit*1.03,limit*1.03)
        ax.axvline(0,color="#8A959C",lw=1,ls=(0,(3,3)))
        ax.set_yticks(np.arange(len(rows)),rows.index,fontsize=13.5);ax.set_xticks(np.linspace(-limit,limit,5))
        ax.tick_params(axis="x",labelsize=12);ax.tick_params(axis="y",length=0,pad=6)
        ax.spines[["left","right","top"]].set_visible(False)
        ax.set_xlabel("Leukemia minus control (percentage points)",fontsize=12.5)
        for i,(cell,row) in enumerate(rows.iterrows()):
            colour="#94652D" if cell=="Monocyte" else "#26758B"
            interval=ax.plot([row.ci95_low_pp,row.ci95_high_pp],[i,i],color=colour,lw=1.7,marker="|",markersize=7)[0]
            interval.set_gid("donor-ci-"+cell.replace(" ","-").replace("/","-"))
            ax.plot(row.difference_pp,i,marker="o",markersize=6.3,color=colour)
    fig.savefig(ALL_TYPES, metadata={"Title": "Peripheral blood cell-type comparisons"})
    plt.close(fig)
    mono = summary.loc["Monocyte"]
    detail = plt.figure(figsize=(8.7, 4.7))
    detail.text(.07, .92, "Monocyte-associated DNA in peripheral blood", fontsize=18, weight="bold")
    detail.text(.07, .85, f"{method_label} estimates from {mono.control_n+mono.leukemia_n:.0f} independent donors", fontsize=10.5)
    detail.text(.07, .71, "Individual donor estimates", fontsize=12, weight="bold")
    detail.text(.07, .65, "Bars show group means ± 1 SD.", fontsize=9.5)
    bars = detail.add_axes([.13,.23,.33,.36])
    donor_bars(bars, donors[donors.cell_type.eq("Monocyte")], 9, diagnoses)
    detail.text(.55, .71, "Difference in group means", fontsize=12, weight="bold")
    detail.text(.55, .65, "Leukemia minus non-oncological controls", fontsize=9.5)
    ax = detail.add_axes([.57, .32, .36, .23])
    ax.axvline(0, ls="--", lw=1, color="#929C9E")
    ax.plot([mono.ci95_low_pp, mono.ci95_high_pp], [.45, .45], "|-", lw=2, ms=10, color="#267570")
    ax.plot(mono.difference_pp, .45, "D", color="#267570")
    ax.text(mono.difference_pp, .73, f"{mono.difference_pp:+.1f} percentage points", ha="center", fontsize=10, weight="bold")
    ax.text(mono.difference_pp, .15, f"95% CI {mono.ci95_low_pp:.1f} to {mono.ci95_high_pp:.1f}", ha="center", fontsize=9)
    lo, hi = min(0, mono.ci95_low_pp), max(0, mono.ci95_high_pp)
    padding = max(2., (hi-lo)*.13)
    ax.set(xlim=(lo-padding, hi+padding), ylim=(0, 1), yticks=[])
    ax.set_xlabel("Difference (percentage points)", fontsize=9)
    ax.tick_params(labelsize=9)
    ax.spines[["left","right","top"]].set_visible(False)
    detail.text(.55,.15, f"Unpaired Student’s t-test, raw p = {p_label(mono.raw_p_value)}", fontsize=9.5)
    detail.text(.07,.045, f"Two-sided pooled-variance test. Monocytes are one of {len(summary)} cell types compared.", fontsize=9)
    detail.savefig(DETAIL, metadata={"Title":"Monocyte-associated DNA in peripheral blood"})
    plt.close(detail)


def legend(all_comparison):
    donors, tests, _, targets = all_comparison
    membership = donors.drop_duplicates("sample")
    cases = membership.loc[membership.group.eq("ALL")]
    controls = membership.group.eq("control").sum()
    material = cases.specimen_compartment.value_counts()
    paragraph = (
        f"G. Estimated reference DNA fractions in {len(cases)} donors with acute lymphoblastic leukemia (ALL, blue) "
        f"and {controls} peripheral-blood controls (teal). The ALL samples included {material.get('Peripheral blood',0)} "
        f"peripheral blood, {material.get('Peripheral blood / bone marrow',0)} blood/marrow and "
        f"{material.get('Bone marrow',0)} bone marrow specimens. Each symbol is one donor and its shape identifies the specimen. "
        "Bars show the mean and one sample standard deviation. Cell types are ordered from left to right by the raw "
        f"two-sided P value of the unpaired Student’s t-test. Of {len(tests)} types tested, {tests.raw_p_value.lt(.05).sum()} "
        "had raw P < 0.05. All such types, monocytes and the additional type with the smallest remaining P value are shown."
    )
    if "HSC/MPP" in targets:
        paragraph += " HSC/MPP denotes hematopoietic stem cells and multipotent progenitors, a combined reference category."
    return paragraph + (
        " Supplementary Table 4 gives all tests, the blood-only sensitivity analysis and the five leading gene-overlapping "
        "CpGs per displayed comparison, ranked by the absolute change in the ALL-minus-control difference after a single-site deletion. It reports the "
        "signed change in percentage points and the overlapping GRCh38 RefGene genes."
    )
