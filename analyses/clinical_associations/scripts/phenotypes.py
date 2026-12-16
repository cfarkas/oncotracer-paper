"""Construct the clinical exposures without using the TF or variant test results."""

import sqlite3
import openpyxl
from common import PAPER, SOURCE, EXT, WORK, np, pd, write, local, result


def hospital():
    db = PAPER / "Fig4/clinical_validation/private/Figure4_clinical_validation.sqlite"
    with sqlite3.connect(f"file:{db}?mode=ro", uri=True) as con:
        b = pd.read_sql(
            """select specimen as sample,100*sum(fraction) as b_eb50
            from model_fractions where method='encoder_BRM_consensus'
            and cell_type in ('Memory B cell','Naive B cell') group by specimen""",
            con,
        ).set_index("sample")
        lab = pd.read_sql(
            """select specimen,compartment,analyte,value,same_day,same_compartment
            from target_alignment where figure4_composition=1""",
            con,
        )
    c = local("tf_coverage").query("group!='CNS'").set_index("sample")
    assert c.donor.is_unique and len(c) == 16 and set(c.index) == set(b.index)
    a = c[["group", "mean_depth_x"]].join(b)
    assert a.b_eb50.between(0, 100).all()
    # No control receives an inferred 0% blast value. Record measurement eligibility only.
    same = lab[(lab.same_day == 1) & (lab.same_compartment == 1)]
    counts = same.groupby(["analyte"]).specimen.nunique()
    assert counts.get("Blasts", 0) == 1
    write(
        pd.DataFrame(
            dict(
                endpoint=["blasts"],
                concurrent_same_compartment=[1],
                eligible_for_test=[False],
                reason=["One time- and compartment-matched measurement"],
            )
        ),
        "clinical_eligibility",
    )
    a["acute_vs_control"] = (a.group != "Control").astype(float)
    for one, other in [("ALL", "Control"), ("AML", "Control"), ("ALL", "AML")]:
        a[one + "_vs_" + other] = (a.group == one).astype(float).where(a.group.isin([one, other]))
    return a


def leukemia():
    meta = pd.read_table(EXT / "results/cohort.tsv").query("blood_or_marrow").set_index("sample")
    table = openpyxl.load_workbook(
        PAPER / "Fig5/raw_data/public_methylomes/GSE280090/tables.xlsx", read_only=True, data_only=True
    )["Table S11"]
    rows = list(table.values)
    assert [rows[2][c] for c in (27, 29, 31)] == ["Blasts (%)"] * 3
    values = pd.DataFrame([r[:33] for r in rows[3:] if r[0]]).set_index(0)
    assert values.index.is_unique
    v = values.loc[meta.id].set_axis(meta.index)
    assert (v[7] == meta.material).all() and (v[8] == meta.lineage).all()
    a = meta[["material", "lineage"]].copy()
    for name, col in [
        ("aspirate_blasts", 27),
        ("biopsy_blasts", 29),
        ("flow_blasts", 31),
        ("age", 2),
        ("leukocytes", 11),
        ("hemoglobin", 16),
        ("platelets", 18),
    ]:
        y = pd.to_numeric(v[col], errors="coerce")
        # Do not replace ranges, lower bounds or narrative entries with estimates.
        if col in (27, 29):
            y = y.where(a.material == "BM")
        if col == 31:
            y = y.where(a.material == v[30])
        a[name] = y
    f = pd.read_table(EXT / "results/external_features.tsv").query("depth=='full'").set_index("sample")
    a["b_eb50"] = 100 * (f["EB50_Memory B cell"] + f["EB50_Naive B cell"])
    a["B_ALL_vs_AML"] = (a.lineage == "B-ALL").astype(float).where(a.lineage.isin(["B-ALL", "AML"]))
    a["marrow_vs_blood"] = (a.material == "BM").astype(float)
    a["mapped_calls"] = pd.read_table(EXT / "results/mapping.tsv").set_index("sample").mapped_calls
    assert len(a) == 38 and a.aspirate_blasts.count() == 25 and a.b_eb50.count() == 36
    for name in ["aspirate_blasts", "biopsy_blasts", "flow_blasts", "b_eb50"]:
        assert a[name].dropna().between(0, 100).all()
    return a


def lymphoma():
    src = PAPER / "Fig3/source_data"
    c = pd.read_table(src / "cases.tsv").set_index("sample")
    a = result("stains").set_index("sample").join(c[["pathology_family", "age_years"]])
    a["large_B_vs_other"] = (a.pathology_family == "Large B-cell").astype(float)
    a["nodal_vs_other"] = c.specimen_organ.str.contains("lymph node", case=False).astype(float)
    a["Hodgkin_vs_other"] = (a.pathology_family == "Hodgkin").astype(float)
    a = a.join(pd.read_table(src / "vus_counts.tsv").set_index("sample").drop(columns="pathology_family"))
    variants = pd.read_table(src / "vus_characterization_all.tsv", low_memory=False)
    for name, classes in [
        ("missense", ["Missense"]),
        ("truncating_or_splice", ["Frameshift", "Stop gained", "Essential splice"]),
        ("synonymous", ["Synonymous"]),
    ]:
        a[name] = (
            variants[variants.effect_group.isin(classes)]
            .groupby("sample")
            .variant_id.nunique()
            .reindex(a.index, fill_value=0)
        )
    a["cancer_vus_pct"] = 100 * a.cancer_list_vus / a.vus_total
    seq = (
        pd.read_csv(PAPER / "Supplementary_Tables/Supp_Table1.csv")
        .set_index("library_id")
        .loc[c.library_id]
    )
    seq.index = c.index
    a = a.join(seq[["mean_depth_x", "primary_accepted_events", "primary_altered_mb"]].astype(float))
    assert len(a) == 17 and a.index.is_unique and a.fields.sum() == 837
    return a


def molecules():
    rows = []
    for tag in ["CTCF", "TSS"]:
        g = local("tf_molecules_" + tag)
        a = g.pivot(index="sample", columns="island", values="mean_pct")
        for j, reg in [(0, "outside"), (1, "inside")]:
            rows.append(a[j].rename(tag + "_" + reg))
        rows.append((a[1] - a[0]).rename(tag + "_island_contrast"))
    pairs = local("tf_linked").query("TSS_island==0 and CTCF_island==0")
    p = pairs.pivot(index="sample", columns="state", values="mean_ctcf_pct")
    rows.extend(
        [
            p.high.rename("CTCF_high_promoter"),
            p.low.rename("CTCF_low_promoter"),
            (p.high - p.low).rename("linked_contrast"),
        ]
    )
    w = local("tf_within_locus").set_index("sample")
    rows.append(w.within_r.where(w.informative_loci >= 3).rename("within_site_r"))
    c = local("tf_coverage").set_index("sample")
    for key in ["core", "near", "below", "cpg_loss_core", "cpg_gain_core"]:
        rows.append((100 * c[key] / c.snvs.replace(0, np.nan)).rename(key + "_per_100_snv"))
    return pd.concat(rows, axis=1)


def motif_frame(a, external):
    base = local("tf_reference").query("hits>0")
    if external:
        counts = np.load(WORK / "motif_counts.npy")
        counts = counts[:, base.index].transpose(0, 2, 1, 3)
        order = pd.read_table(EXT / "results/cohort.tsv").query("blood_or_marrow")["sample"]
        assert order.tolist() == a.index.tolist()
    else:
        orig = local("tf_native")

        def block(region, key):
            return (
                orig.pivot(index="sample", columns="matrix", values=region + "_" + key)
                .loc[a.index, base.matrix]
                .to_numpy()
            )

        counts = np.stack(
            [
                np.stack([block(region, k) for k in ["n", "m", "h"]], axis=-1)
                for region in ["center", "flank"]
            ]
        )
    assert counts.shape == (2, len(a), 754, 3)
    n, m, h = counts.transpose(3, 0, 1, 2)
    rows = {}
    for kind, num in [("modified", m + h), ("5mC", m), ("5hmC", h)]:
        center, flank = 100 * num / n
        for location, values in [("center", center), ("center_minus_flank", center - flank)]:
            rows.update(
                {f"{x.matrix}|{x.tf}|{kind}|{location}": y for x, y in zip(base.itertuples(), values.T)}
            )
    return pd.DataFrame(rows, index=a.index)


if __name__ == "__main__":
    h = lymphoma()
    write(h.reset_index(), "lymphoma")
    a = hospital()
    b = leukemia()
    print(a.b_eb50.describe(), b.count())
    write(a.join(molecules()).reset_index(), "molecules")
    write(b.reset_index(), "external_clinical")
    for key, donors in [("local", a), ("external", b)]:
        x = motif_frame(donors, key == "external")
        x.to_pickle(WORK / (key + "_motif.pkl"))
        write(x[[col for col in x if col.startswith("MA0139.1|")]].reset_index(), key + "_ctcf")
