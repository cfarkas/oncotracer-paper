"""Reconcile hospital episodes with Figure 4 without exporting patient identifiers."""
from __future__ import annotations

import hashlib
import itertools
import json
import os
import re
import sqlite3
import sys
import tempfile
import unicodedata
from pathlib import Path

import numpy as np
import pandas as pd
from openpyxl import load_workbook
from scipy.stats import rankdata, ttest_ind

HERE = Path(__file__).resolve().parent
FIG = HERE.parent
PAPER = FIG.parent
PRIVATE = HERE / "private"
SOURCE = PAPER / "metadata/solicitud_hematologia/pacientes_recibidos_20261211"
HOSPITAL = SOURCE / "PACIENTES.xlsx"
REGISTRY = PAPER / "metadata/original_database.xlsx"
SRC = FIG / "source_data"
LANDSCAPE = SRC / "figure4_methylation_landscape.tsv"
FRACTIONS = SRC / "blood_model_update/patient_projections.tsv"
DONORS = SRC / "all_vs_controls_donor_fractions.tsv"
MODEL_NAMES = PAPER / "Supp3/Supplementary_Table_Figure_S3.csv"
NEW = PAPER / "run_settings/ont_nov2026_pool/state/blood_application/predictions.npz"
VAE = FIG/"blood_strategies/adult_bulk_vae/tuning_20261208/clinical_fractions.tsv"
XATTN = FIG/"blood_strategies/region_attention_benchmark/results/clinical_fractions.tsv"
M = "encoder_BRM_consensus"
CLASS_B = {"Naive B cell","Memory B cell"}

# The hospital expressly distinguishes the two leukemias of LocalStudyd0819eb624c4dbe5 and links three codes to one AML history.
HOSPITAL_COLUMNS = ("codes","diagnosis","diagnosis_date","committee_date","source_reference","cbc_status","cbc_date",
                     "hb_g_dl","wbc_per_ul","anc_per_ul","platelets_per_ul","blood_blasts_pct","cbc_notes","marrow_status",
                     "marrow_date","marrow_quality","marrow_blasts_pct","marrow_notes","episode_notes")
CODE = re.compile(r"\bONCO-\d+(?:\.\d+)?\b")
RAW_COUNTS = LocalLocal4268a688fb60f3a9
def tsv(path):
    return pd.read_csv(path,sep="\t",keep_default_na=False)


def norm(value):
    return " ".join(re.findall(r"[A-Z0-9]+", "".join(c for c in unicodedata.normalize("NFKD",str(value or "").upper())
                                                       if not unicodedata.combining(c))))


def rut(value):
    compact=re.sub(r"[.\s-]","",str(value or "").upper())
    if not re.fullmatch(r"\d{6,8}[\dK]",compact):
        return "",False
    check=(11-sum(int(d)*(2+i%6) for i,d in enumerate(reversed(compact[:-1])))%11)%11
    return compact,compact[-1]==("K" if check==10 else str(check))


def date_string(value):
    if not value or isinstance(value,str) and ("APLICA" in value or "INFORMA" in value):
        return None
    dt=pd.to_datetime(value,errors="coerce")
    return None if pd.isna(dt) else dt.date().isoformat()


def digest(path):
    with path.open("rb") as src:
        return hashlib.file_digest(src,"sha256").hexdigest()


def hospital_class(diagnosis, specialty, followup):
    d=norm(diagnosis)
    if "CARDIOLOGIA" in norm(specialty): return "Non-oncologic cardiology"
    if "CANCER DESCARTADO" in d: return "Cancer excluded; lupus"
    if "EPENDIMOMA" in d: return "CNS ependymoma"
    if d.startswith("LLA T"):return "T-ALL"
    if d.startswith("LLA B") or d.startswith("LLA PRE B"):return "B-ALL"
    if d.startswith("LMA"):return "AML"
    if "NO ENCONTRADA" in norm(followup):return "Record unavailable"
    return "Unresolved"


def documents():
    workbook=load_workbook(HOSPITAL,read_only=True,data_only=True)
    identities, episode_sheet=workbook.worksheets
    rawbook=load_workbook(REGISTRY,read_only=True,data_only=True)
    all_rows=iter(rawbook["oncotracer_ai"].values)
    header=list(next(all_rows))
    reg={r[header.index("codigo_muestra")]:r for r in all_rows if r[header.index("codigo_muestra")]}
    codes, identity, name_tokens = {}, [], set()
    for excel_row,r in enumerate(list(identities.values)[1:],2):
        r=tuple(r)+(None,)*5
        oncos=CODE.findall(str(r[2]))
        if not oncos:
            raise ValueError(f"No ONCO code in identity row {excel_row}")
        contact=r[0]
        name_tokens.update(re.findall(r"[^\W\d_]+",str(contact)))
        for code in oncos:
            rr=reg[code]
            hospital_id,hcheck=rut(r[1])
            registry_id,rcheck=rut(rr[header.index("RUT")])
            original=" ".join(str(rr[i] or "") for i,v in enumerate(header) if v=="nombre_paciente")
            name_match=norm(original)==norm(contact)
            partial=bool(set(norm(original).split())) and set(norm(original).split()).issubset(set(norm(contact).split()))
            if registry_id and hospital_id and registry_id!=hospital_id: status="Identifier conflict"
            elif hospital_id and hcheck and rcheck and hospital_id==registry_id and name_match: status="Code, name and verified RUT agree"
            elif name_match:status="Code and full name agree; RUT unverified"
            elif partial:status="Code and partial name agree; valid RUT unavailable in registry"
            else:status="Unresolved identity"
            if code in codes: raise ValueError("Duplicate alias in hospital identity sheet")
            codes[code]=dict(person=oncos[0],specialty=r[3] or "",status=status)
            identity.append(dict(specimen=code,person_key=oncos[0],identity_sheet_row=excel_row,identity_check=status,
                                 full_name_agrees=int(name_match),rut_checkdigit_agrees=int(bool(hcheck and rcheck and hospital_id==registry_id))))
    def redact(value):
        if value is None: return None
        value=str(value)
        for token in name_tokens:
            if len(token)>2: value=re.sub(r"\b"+re.escape(token)+r"\b","[omitido]",value,flags=re.I)
        value=re.sub(r"[A-Za-z0-9_.+-]+@[A-Za-z0-9.-]+|\b\d{1,2}\.\d{3}\.\d{3}-[0-9Kk]\b","[omitido]",value)
        return value
    episodes,links=[],[]
    content=list(episode_sheet.values)
    expected=["Sigla ONCO","Diagnóstico","Fecha diagnóstico","Fecha comité","Fuente (archivo/página)","Estado hemograma",
              "Fecha hemograma","Hb (g/dL)","Leucocitos (/µL)","RAN (/µL)","Plaquetas (/µL)","Blastos SP (%)",
              "Otros hallazgos hemograma","Estado mielograma","Fecha mielograma","Calidad de muestra / celularidad",
              "Blastos MO (%)","Hallazgos / conclusión mielograma","Observaciones"]
    actual=list(content[2])
    if len(set(actual))!=len(actual) or set(actual)!=set(expected):
        raise ValueError("Review clinical source headers before importing a changed hospital workbook")
    for row,r in enumerate(content[3:],4):
        if not any(r):continue
        row_values=dict(zip(actual,(*r,*[None]*len(actual))))
        values={k:row_values[title] for k,title in zip(HOSPITAL_COLUMNS,expected)}
        oncos=CODE.findall(str(values.pop("codes")))
        if not oncos or len({codes[c]["person"] for c in oncos})!=1:raise ValueError("Unresolved episode")
        key="E"+str(row).zfill(2)
        first=oncos[0]
        values.pop("source_reference")  # original file and page remain in the restricted source workbook
        for fld in list(values):
            if fld.endswith("_date"): values[fld]=date_string(values[fld])
            elif isinstance(values[fld],str):values[fld]=redact(values[fld])
        dx=hospital_class(values["diagnosis"],codes[first]["specialty"],values["episode_notes"])
        episodes.append(dict(episode=key,person_key=codes[first]["person"],source_sheet=2,source_row=row,clinical_class=dx,source_status="Unverified hospital annotation; paper membership takes precedence",**values))
        links.extend(dict(episode=key,specimen=c) for c in oncos)
    if set(codes)!={r["specimen"] for r in links}:raise ValueError("Hospital tabs have different specimen inventories")
    return pd.DataFrame(identity),pd.DataFrame(episodes),pd.DataFrame(links)


def specimens(identity, episodes, links):
    master=pd.read_csv(PAPER/"metadata/patient_metadata.csv",dtype=str,keep_default_na=False)
    reg=master[master.record_type.eq("registry_specimen")].set_index("canonical_specimen_id",verify_integrity=True)
    plot=tsv(LANDSCAPE).set_index("sample",verify_integrity=True)
    comp=set(tsv(FRACTIONS)["sample"])
    confirmed_materials=tsv(PAPER/"metadata/specimen_compartment_confirmations.tsv").drop_duplicates(["sample","specimen_compartment"])
    if confirmed_materials["sample"].duplicated().any():raise ValueError("Inconsistent confirmations for one sample")
    confirmed_materials=confirmed_materials.set_index("sample").specimen_compartment
    clinical_map=links.merge(episodes[["episode","clinical_class"]],validate="many_to_one").set_index("specimen").clinical_class
    historical=tsv(DONORS)[["sample","group"]].drop_duplicates().set_index("sample",verify_integrity=True).group
    ident=identity.set_index("specimen")
    samples=list(dict.fromkeys([*reg.index,*identity.specimen,*plot.index,*sorted(comp)]))
    result=[]
    for sid in samples:
        row=reg.loc[sid] if sid in reg.index else {}
        fig=plot.loc[sid] if sid in plot.index else {}
        blood=date_string(row.get("fecha_obtencion_sangre_perisférica"))
        marrow=date_string(row.get("fecha_obtencion_muestra_medula_osea"))
        source=fig.get("source_specimen_compartment") or row.get("specimen_compartment") or row.get("tipo_muestra","")
        component={"Peripheral blood":"Peripheral blood","Blood":"Peripheral blood","Bone marrow":"Bone marrow",
                   "CNS tissue":"CNS tissue","CNS":"CNS tissue","Peripheral blood / bone marrow":"Ambiguous blood or marrow"}.get(source)
        if component is None:
            material=norm(source)
            component=("Ambiguous blood or marrow" if "SANGRE" in material and "MEDULA" in material else
                       "Bone marrow" if "MEDULA OSEA" in material else "Peripheral blood" if "SANGRE PERIFERICA" in material else "Unknown")
        confirmation=confirmed_materials.get(sid,"")
        resolution="Source register"
        if component=="Unknown" and fig.get("specimen")=="Blood":
            component="Peripheral blood"
            resolution=("Investigator-confirmed blood" if confirmation=="Peripheral blood" else
                        "Current Figure 4 blood designation; historical compartment conflict" if confirmation else "Current Figure 4 blood designation")
        elif component=="Unknown" and confirmation in {"Peripheral blood","Bone marrow","CNS tissue"}:
            component=confirmation
            resolution="Historical specimen confirmation"
        if component=="Ambiguous blood or marrow":
            resolution="Combined registration; draw of sequenced aliquot unspecified"
        dx=clinical_map.get(sid,"")
        prev=historical.get(sid,"")
        issue=""
        if dx=="Non-oncologic cardiology" and prev=="ALL": issue="Hospital annotation conflicts with the paper. Investigator confirms retention in the original ALL group."
        elif dx=="Cancer excluded; lupus":issue="Hospital reports a discharge diagnosis of lupus; this disputed annotation does not alter the paper diagnosis or analytic group."
        elif dx=="Record unavailable":issue="Hospital could not locate chart. Retain paper classification and keep hospital measurements missing."
        elif dx=="CNS ependymoma":issue="Figure 4 designates blood in the CNS disease cohort; an older specimen confirmation says CNS tissue. No blood-model fraction output."
        elif sid=="LocalStudy46958559397e6507":issue="B-ALL debut in 2024; later blood sample on date of a distinct marrow AML/MDS assessment. Episode-specific adjudication needed."
        elif sid=="LocalStudy6f449086d666035d":issue="Marrow reports AML at discharge and MDS with excess blasts at committee. Keep both descriptions."
        elif sid=="LocalLocal2a9e7f04d339fba9":issue="No hospital ONCO-code linkage. Barcode position alone does not establish identity."
        result.append(dict(specimen=sid,person_key=ident.at[sid,"person_key"] if sid in ident.index else sid,
             registry_diagnosis=row.get("clinical_diagnosis_current",""),hospital_class=dx,hospital_evidence_status=("Disputed external source; unverified" if dx else "No hospital episode supplied"),figure4_clinical_group=fig.get("clinical_group",""),
             figure4_all_control_group=prev,domain=fig.get("domain",""),figure4_display_specimen=fig.get("specimen",""),
             in_figure4_landscape=int(sid in plot.index),source_compartment=source,historical_compartment_confirmation=confirmation,validation_compartment=component,compartment_basis=resolution,draw_blood=blood,draw_marrow=marrow,
             collection_phase=row.get("muestra_momento",""),figure4_composition=int(sid in comp),reconciliation=issue))
    return pd.DataFrame(result)


def lab_values(episodes):
    out=[]
    def add(row,comp,datefield,quantity,value,units,origin,method,cell=None):
        if pd.isna(value):return
        value=float(value)
        if value<0 or (units=="%" and value>100):raise ValueError("Invalid laboratory value")
        out.append(dict(episode=row.episode,compartment=comp,lab_date=getattr(row,datefield),analyte=quantity,value=value,
                        unit=units,assay=method,source_field=origin,comparable_cell=cell))
    for row in episodes.itertuples():
        for name,(comp,datefield,quantity,units) in RAW_COUNTS.items():
            add(row,comp,datefield,quantity,getattr(row,name),units,name,"Marrow morphology" if comp=="Bone marrow" else "CBC / reported differential")
        if pd.notna(row.anc_per_ul) and pd.notna(row.wbc_per_ul) and row.wbc_per_ul>0:
            add(row,"Peripheral blood","cbc_date","Neutrophils",100*row.anc_per_ul/row.wbc_per_ul,"%","100 × ANC / WBC","CBC derived differential","Neutrophil")
        for label,needle,cell in [("Monocytes","monocitos","Monocyte"),("Segmented neutrophils","segmentados",None)]:
            m=re.search(r"\b"+needle+r"\s+(\d+(?:[.,]\d+)?)\s*%",str(row.cbc_notes),re.I)
            if m:add(row,"Peripheral blood","cbc_date",label,m[1].replace(",","."),"%","cbc_notes","Reported differential",cell)
        # Extract explicitly named marrow series while preserving their broader morphology definitions.
        for label,needle in [("Erythroid series","serie eritroide|serie roja"),("Myeloid series","mieloide"),
                             ("Lymphoid series","linfoide"),("Granulocytic series","granuloc[ií]tica"),("Lymphocytes","linfocitos")]:
            m=re.search(r"(?:^|[,;:]\s*|\bserie\s+)("+needle+r")\s+(\d+(?:[.,]\d+)?)\s*%",str(row.marrow_notes),re.I)
            if m:add(row,"Bone marrow","marrow_date",label,m[2].replace(",","."),"%","marrow_notes","Marrow morphology")
    out=pd.DataFrame(out)
    out.insert(0,"lab_id",range(1,len(out)+1))
    return out


def align(labs, links, spec):
    obs=labs.merge(links,on="episode",validate="many_to_many").merge(spec,on="specimen",validate="many_to_one")
    obs["draw_date"]=np.where(obs.compartment.eq("Peripheral blood"),obs.draw_blood,obs.draw_marrow)
    obs["days_draw_minus_lab"]=(pd.to_datetime(obs.draw_date)-pd.to_datetime(obs.lab_date)).dt.days.astype("Int64")
    obs["same_compartment"]=obs.compartment.eq(obs.validation_compartment)
    obs["same_day"]=obs.days_draw_minus_lab.eq(0).fillna(False)
    obs["aliquot_confirmed"]=False
    reasons=[]
    for r in obs.itertuples():
        if not r.figure4_composition: reason="No Figure 4 blood-model projection"
        elif r.validation_compartment=="Ambiguous blood or marrow": reason="Sequenced compartment unresolved"
        elif not r.same_compartment: reason="Different specimen compartment"
        elif pd.isna(r.days_draw_minus_lab): reason="Specimen or lab date unavailable"
        elif not r.same_day: reason="Collection dates differ"
        elif pd.isna(r.comparable_cell): reason="No directly comparable model target or denominator"
        else:reason="Same-day research proxy; aliquot and denominator equivalence unconfirmed"
        reasons.append(reason)
    obs["comparison_status"]=reasons
    obs["source_status"]="Disputed external source; requires original report and specimen linkage"
    return obs[["lab_id","specimen","person_key","episode","compartment","analyte","value","unit","comparable_cell","draw_date","lab_date",
                "days_draw_minus_lab","same_compartment","same_day","aliquot_confirmed","figure4_composition","comparison_status","source_status"]]




def model_fractions():
    sys.path.insert(0,str(FIG/"read_attention"))
    import score
    initial_samples,classes,pred=score.clinical_predictions()
    results={}
    def register(sample,method,values,context,override=False):
        arr=np.asarray(values,dtype=float)
        if arr.shape!=(len(classes),):raise ValueError("Incorrect class count")
        if np.isfinite(arr).all() and (np.min(arr)<-1e-6 or not np.isclose(arr.sum(),1,atol=2e-5)):
            raise ValueError(f"Invalid composition for {method}")
        if np.isfinite(arr).any() and not np.isfinite(arr).all():
            raise ValueError(f"Partial fraction row for {method}")
        if (sample,method) in results and not override:
            np.testing.assert_allclose(results[sample,method][0],arr,atol=3e-6,rtol=3e-6,equal_nan=True)
        results[sample,method]=arr,context
    for method,matrix in pred.items():
        for sid,arr in zip(initial_samples,matrix):register(sid,method,arr,"Original 12 libraries")
    with np.load(NEW,allow_pickle=False) as z:
        np.testing.assert_array_equal(z["classes"],classes)
        for key in z:
            if key.startswith("pred_"):
                for sid,arr in zip(z["samples"],z[key]):
                    register(sid,key[5:],arr,"Four subsequently processed libraries")
    def add_matrix(file,columns,context):
        table=tsv(file)
        for column,method in columns.items():
            matrix=table.pivot(index="sample",columns="cell_type",values=column).loc[:,classes].apply(pd.to_numeric,errors="raise")
            for sid,arr in matrix.iterrows():
                register(sid,method,arr.to_numpy(),context,override=(column=="comparison_fraction"))
    add_matrix(FRACTIONS,{"consensus_fraction":M,"encoder_fraction":"encoder_decoder","bayesian_fraction":"BRM",
                "marker_nnls_fraction":"NNLS_reproducible","adult_vae_fraction":"adult_bulk_vae",
                "comparison_fraction":"NNLS_incumbent"},"Figure 4 displayed fractions")
    add_matrix(VAE,{"bulk_vae":"bulk_vae","tuned_bulk_vae":"tuned_bulk_vae"},"Variational model comparison")
    add_matrix(XATTN,{"blood_region_transformer":"blood_region_transformer"},"Cross-attention comparison")
    replay=PRIVATE/"frozen_model_replay.npz"
    with np.load(replay,allow_pickle=False) as z:
        np.testing.assert_array_equal(z["classes"],classes)
        for method in set(z.files)-{"classes","samples"}:
            for sid,arr in zip(z["samples"],z[method]):
                if (sid,method) in results:
                    np.testing.assert_allclose(results[sid,method][0],arr,rtol=2e-5,atol=2e-5,equal_nan=True)
                else:
                    register(sid,method,arr,"Frozen replay on subsequently processed libraries")
    names=pd.read_csv(MODEL_NAMES).query("panel == 'Blood · 17 states'").drop_duplicates("method").set_index("method")
    if set(method for _,method in results)!=set(names.index):raise ValueError("Methods differ from Supplementary Figure 3")
    records=[]
    for (sid,method),(arr,src) in sorted(results.items()):
        records.extend((sid,method,cl,p,src) for cl,p in zip(classes,arr))
    return pd.DataFrame(records,columns=["specimen","method","cell_type","fraction","source"]),names[["method_acronym","method_label"]].reset_index()


def case_control(spec, fractions, methods):
    clinical=spec.set_index("specimen",verify_integrity=True)
    possible=clinical[clinical.figure4_composition.eq(1)]
    groups=possible.loc[possible.figure4_all_control_group.isin(["ALL","control"])].copy()
    groups["target"]=groups.figure4_all_control_group.eq("ALL").astype(int)
    original=tsv(DONORS)[["sample","group"]].drop_duplicates().set_index("sample")["group"].sort_index()
    pd.testing.assert_series_equal(groups.figure4_all_control_group.sort_index(),original,check_names=False)
    registry=pd.read_csv(PAPER/"metadata/patient_metadata.csv",dtype=str,keep_default_na=False).query("record_type=='registry_specimen'").set_index("canonical_specimen_id")
    provisional=set(json.loads((PAPER/"run_settings/ont_nov2026_pool/state/registry_update.json").read_text())["distinct_provisional_controls"])
    donor_ids=[]
    for sid in groups.index:
        identifier,valid=rut(registry.at[sid,"RUT"])
        if not valid:
            # The paper fixes the same distinct clinical cases even when the identifier has a nonvalid check digit.
            # If normalized digits exist, retain them internally for deduplication; never write the identifier.
            if identifier:
                identifier="recorded:"+identifier
            elif sid in provisional:
                identifier="provisional-control:"+sid
            else:
                identifier="paper-code:"+sid
        donor_ids.append(identifier)
    if len(set(donor_ids))!=len(groups):raise ValueError("Multiple specimens of same donor in diagnosis comparison")
    fractions=fractions[fractions.cell_type.isin(CLASS_B)]
    b=fractions.groupby(["specimen","method"]).fraction.sum(min_count=2).unstack("method").reindex(index=groups.index,columns=methods.method)
    selection={"Original paper ALL and controls":np.ones(len(groups),dtype=bool)}
    rows=[]
    for label,keep in selection.items():
        x=b.loc[keep]
        truth=groups.loc[x.index,"target"].to_numpy()
        npos,nneg=int(truth.sum()),int((truth==0).sum())
        if min(npos,nneg)<1:continue
        assignments=np.array(list(itertools.combinations(range(len(x)),npos)))
        for method in b.columns:
            scores=x[method].to_numpy(dtype=float)
            rec=dict(design=label,method=method,cases=npos,controls=nneg,available=int(np.isfinite(scores).sum()),auc=None,raw_exact_p=None,assignments=None)
            if np.isfinite(scores).all():
                ranks=rankdata(scores)
                offset=npos*(npos+1)/2
                auc=float((ranks[truth.astype(bool)].sum()-offset)/(npos*nneg))
                null=(ranks[assignments].sum(axis=1)-offset)/(npos*nneg)
                p=float(np.mean(abs(null-.5)>=abs(auc-.5)-1e-12))
                rec.update(auc=auc,raw_exact_p=p,assignments=len(null))
            rows.append(rec)
    donor_scores=b.rename_axis(index="specimen",columns="method").stack(future_stack=True).rename("b_reference_fraction").reset_index()
    donor_scores=donor_scores.merge(groups[["target","validation_compartment"]],left_on="specimen",right_index=True,validate="many_to_one")
    return pd.DataFrame(rows),donor_scores


def figure4_contrast(spec):
    src=tsv(DONORS)
    original=tsv(SRC/"all_vs_controls_cell_type_tests.tsv").set_index("cell_type")
    membership=spec.set_index("specimen").figure4_all_control_group
    if not src["sample"].map(membership).eq(src.group).all():raise ValueError("Paper group allocation changed")
    out=[]
    for cell,g in src.groupby("cell_type"):
        controls=g.loc[g.group.eq("control"),"percent"].to_numpy(float)
        cases=g.loc[g.group.eq("ALL"),"percent"].to_numpy(float)
        test=ttest_ind(cases,controls,equal_var=True)
        ci=test.confidence_interval()
        expected=original.loc[cell]
        np.testing.assert_allclose([len(cases),len(controls),cases.mean()-controls.mean(),test.pvalue],
            [expected.all_n,expected.control_n,expected.difference_pp,expected.raw_p_value],atol=2e-9)
        out.append(dict(cell_type=cell,cases=len(cases),controls=len(controls),case_mean_pct=cases.mean(),
               control_mean_pct=controls.mean(),difference_pp=cases.mean()-controls.mean(),ci_low_pp=ci.low,ci_high_pp=ci.high,raw_p=test.pvalue))
    return pd.DataFrame(out).sort_values("raw_p")


def clinical_pair_details(aligned, fractions):
    pairs=aligned[aligned.figure4_composition.eq(1)&aligned.comparable_cell.notna()].copy()
    cols=["specimen","method","cell_type","fraction"]
    pairs=pairs.merge(fractions[cols],left_on=["specimen","comparable_cell"],right_on=["specimen","cell_type"],validate="many_to_many")
    pairs["estimated_reference_DNA_pct"]=100*pairs.pop("fraction")
    pairs["clinical_leukocyte_pct"]=pairs["value"]
    proxy=pairs.same_compartment&pairs.same_day
    pairs["same_day_proxy_difference_pp"]=np.where(proxy,pairs.estimated_reference_DNA_pct-pairs.clinical_leukocyte_pct,np.nan)
    return pairs[["specimen","episode","lab_id","analyte","comparable_cell","method","clinical_leukocyte_pct",
                  "estimated_reference_DNA_pct","days_draw_minus_lab","same_compartment","same_day","comparison_status","same_day_proxy_difference_pp"]]


def persist(tables):
    import openpyxl
    from openpyxl.styles import Font,PatternFill
    from openpyxl.utils import get_column_letter
    os.umask(0o077)
    PRIVATE.mkdir(mode=0o700,exist_ok=True)
    with tempfile.TemporaryDirectory(dir=PRIVATE) as tmp:
        tmp=Path(tmp)
        db=tmp/"Figure4_clinical_validation.sqlite"
        with sqlite3.connect(db) as conn:
            for name,frame in tables.items():frame.to_sql(name,conn,index=False,if_exists="fail")
            for name,fields in [("specimens","specimen"),("hospital_identity","specimen"),("hospital_episodes","episode"),
                    ("episode_specimens","specimen"),("measurements","lab_id"),("target_alignment","lab_id,specimen"),
                    ("model_fractions","specimen,method,cell_type"),("models","method"),("diagnosis_benchmark","design,method"),
                    ("figure4_contrast","cell_type")]:
                conn.execute(f"CREATE UNIQUE INDEX key_{name} ON {name}({fields})")
            for name,key,reference,rkey in [("episode_specimens","episode","hospital_episodes","episode"),
                    ("episode_specimens","specimen","specimens","specimen"),("measurements","episode","hospital_episodes","episode"),
                    ("model_fractions","specimen","specimens","specimen"),("model_fractions","method","models","method"),
                    ("target_alignment","lab_id","measurements","lab_id")]:
                query=f"SELECT COUNT(*) FROM {name} t LEFT JOIN {reference} r ON t.{key}=r.{rkey} WHERE r.{rkey} IS NULL"
                if conn.execute(query).fetchone()[0]:raise ValueError("Orphan rows in "+name)
            assert conn.execute("PRAGMA integrity_check").fetchone()==("ok",)
        excel=tmp/"Figure4_clinical_validation.xlsx"
        with pd.ExcelWriter(excel,engine="openpyxl") as writer:
            for name,df in tables.items():
                df.to_excel(writer,sheet_name=name,index=False)
                sheet=writer.sheets[name];sheet.freeze_panes="B2";sheet.auto_filter.ref=sheet.dimensions
                for cell in sheet[1]:
                    cell.font=Font(bold=True,color="FFFFFF");cell.fill=PatternFill("solid",fgColor="204657")
                for i,col in enumerate(df.columns,1):
                    widths=df[col].dropna().astype(str).str.len()
                    sheet.column_dimensions[get_column_letter(i)].width=min(54,max(len(col),int(widths.quantile(.85)) if len(widths) else 0)+2)
        check=openpyxl.load_workbook(excel,read_only=True)
        assert all(check[k].max_row==len(v)+1 for k,v in tables.items())
        check.close()
        for f in (db,excel):
            f.chmod(0o600);f.replace(PRIVATE/f.name)




def flow_details(episodes,links):
    # Supplementary percentages are transcribed from the hospital narrative, including different laboratories.
    # A date is used only where the text explicitly ties the result to that date.
    reported=LocalLocal0cd663dd9ef2434c
    by_code=links.set_index("specimen").episode
    by_episode=episodes.set_index("episode")
    out=[]
    for code,f,evidence,material,lab,value,date in reported:
        key=by_code[code]
        if evidence not in by_episode.at[key,f]:raise ValueError("Review changed hospital flow narrative at "+key)
        out.append(dict(episode=key,pct=value,compartment=material,service=lab,explicit_date=date,source_field=f,date_basis=("Day and month in narrative; year from the episode" if date else "Date not explicit"),
                   target="Flow-reported population percentage" if code=="LocalStudy0d60789243b80253" else "Flow-reported blasts",
                   clinical_use="Additional diagnostic evidence; no corresponding model blast output"))
    return pd.DataFrame(out)


def main():
    os.umask(0o077)
    identity,episodes,links=documents()
    spec=specimens(identity,episodes,links)
    labs=lab_values(episodes)
    alignments=align(labs,links,spec)
    fractions,methods=model_fractions()
    secondary,donor_scores=case_control(spec,fractions,methods)
    contrast=figure4_contrast(spec)
    libraries=pd.read_csv(PAPER/"Supplementary_Tables/Supp_Table1.csv",keep_default_na=False)
    libraries=libraries[["library_id","collection","sample","specimen_id","analysis_role","specimen_compartment","clinical_diagnosis"]]
    displayed=pd.read_csv(PAPER/"Supplementary_Tables/Supp_Table4.csv",keep_default_na=False)
    fraction_fields = (
        "panel record_type sample domain specimen sample_index component method reference fraction percent "
        "denominator display_status lower90 upper90 observed_CpGs_min reference_subtype_id reference_fit_min "
        "reference_fit_max peripheral_leukemia_group all_donor_group peripheral_all_group"
    ).split()
    displayed=displayed.loc[displayed.section=="fractions",fraction_fields].copy()
    for col in ["fraction","percent","lower90","upper90","observed_CpGs_min","reference_fit_min","reference_fit_max"]:
        displayed[col]=pd.to_numeric(displayed[col].replace({"NA":None,"":None}),errors="raise")
    if set(displayed["sample"])!=set(libraries.loc[libraries.collection.eq("ONT"),"sample"]):
        raise ValueError("Published Figure 4 projection inventory does not cover the original ONT libraries")
    original_all=set(displayed.loc[displayed.all_donor_group.eq("ALL"),"sample"])
    if original_all and original_all!=set(spec.loc[spec.figure4_all_control_group.eq("ALL"),"specimen"]):
        raise ValueError("ALL membership differs from Supplementary Table 4")
    registry=pd.read_csv(PAPER/"metadata/patient_metadata.csv",dtype=str,keep_default_na=False)
    registry=registry[["record_id","record_type","canonical_specimen_id","source_specimen_ids_json","data_collections_json","sequencing_platforms_json","clinical_diagnosis_current"]]
    if libraries.library_id.duplicated().any() or registry.record_id.duplicated().any():raise ValueError("Library or registry keys duplicated")
    coverage=fractions.groupby(["specimen","method"],as_index=False).fraction.count().rename(columns={"fraction":"finite_states"})
    calls=spec[["specimen","figure4_composition","figure4_all_control_group","domain","in_figure4_landscape"]].merge(methods,how="cross")
    calls=calls.merge(coverage,on=["specimen","method"],how="left",validate="one_to_one")
    calls["status"]=np.select([calls.figure4_composition.eq(0),calls.finite_states.eq(17),calls.finite_states.isna()],
       ["Outside original Figure 4 blood-model cohort","Estimated","No stored estimate"],default="Model abstention at original coverage threshold")
    if calls.loc[calls.figure4_composition.eq(1),"finite_states"].isna().any():raise ValueError("Incomplete attempted model inventory")
    matched=alignments[alignments.figure4_composition.eq(1)&alignments.same_compartment&alignments.same_day]
    proxy=matched[matched.comparable_cell.notna()]
    flow=flow_details(episodes,links)
    def summary(label,value):
        return {"measure":label,"value":str(value)}
    findings=pd.DataFrame([summary("Paper registry records retained",len(registry)),summary("Main paper library inventory retained",len(libraries)),summary("Original ONT libraries in Figure 4 projection source",displayed["sample"].nunique()),summary("Current Figure 4 landscape points retained",len(tsv(LANDSCAPE))),summary("Hospital patients",identity.person_key.nunique()),
        summary("Hospital diagnostic episodes",len(episodes)),summary("Hospital specimen codes",len(identity)),
        summary("Hospital specimen codes with Figure 4 blood-model predictions",spec[spec.hospital_class.ne("")&spec.figure4_composition.eq(1)].specimen.nunique()),
        summary("Blood-model specimens including registry controls",spec.figure4_composition.sum()),
        summary("Clinical baseline CBCs with WBC measured",episodes.wbc_per_ul.notna().sum()),
        summary("Clinical baseline marrow morphology blast percentages",episodes.marrow_blasts_pct.notna().sum()),
        summary("Baseline same-day/material morphology or CBC records with a blood-model projection",matched.specimen.nunique()),
        summary("Same-day matching normal-cell differential proxies",len(proxy)),
        summary("Specimen-linked independent 17-state reference compositions",0),
        summary("Original Figure 4 ALL cases retained",int(contrast.cases.max())),
        summary("Original Figure 4 controls retained",int(contrast.controls.max())),
        summary("Frozen models represented",len(methods))])
    sources=pd.DataFrame([dict(source=str(p.relative_to(PAPER)),sha256=digest(p)) for p in
      [HOSPITAL,SOURCE/"mail_source.json",REGISTRY,PAPER/"metadata/patient_metadata.csv",PAPER/"metadata/specimen_compartment_confirmations.tsv",LANDSCAPE,FRACTIONS,MODEL_NAMES,
       DONORS,SRC/"all_vs_controls_cell_type_tests.tsv",NEW,VAE,XATTN,PAPER/"Supplementary_Tables/Supp_Table1.csv",PAPER/"Supplementary_Tables/Supp_Table4.csv",PRIVATE/"frozen_model_replay.npz",HERE/"replay_models.py",HERE/"build.py"]])
    guide=pd.DataFrame([
      ("Hospital scope","Hospital statements are unverified source observations. The investigator explicitly instructed retention of all original diagnoses, samples and cohort assignments. The original workbook and email are restricted. Row numbers preserve provenance."),
      ("Identity","Routine linkage uses ONCO code, name comparison and RUT check digit when available. The database retains verification status and project codes."),
      ("Dates","Use collection dates, never sequencing, receipt or diagnostic dates as substitutes. Positive days_draw_minus_lab means the sequencing specimen was collected later."),
      ("Compartments","The material as displayed in Figure 4 is reported separately from the underlying source. A combined blood/marrow registration cannot support a compartment-specific comparison."),
      ("Measurements","Structured counts are stored in their native units. Derived neutrophils are 100 × ANC / WBC. Missing measurements remain missing. Row-level narratives preserve additional measurements and the laboratory context."),
      ("Denominators","The model estimates DNA fractions conditional on 17 normal reference states. Routine blood leukocyte percentages and marrow morphology or flow use different denominators. There is no blast class in these predictions."),
      ("Direct validation","A normal-cell fraction comparison requires a matched target, time and compartment, and a compatible cell denominator. No specimen has an independent 17-state vector or a confirmed matched aliquot."),
      ("Diagnosis endpoint","Retrospective rank association between the sum of Naive and Memory B reference fractions and the original paper ALL/control labels. The labels are independent of the disputed hospital email. Six cases and seven controls constitute the original contrast. Treatment, subtype and specimen compartment affect interpretation."),
      ("Statistical unit","One donor contributes one score. The exact two-sided null permutes case labels at fixed group sizes using midranks for ties. All models are frozen. ED is reported separately for exploratory B-lineage ranking. A blank AUC indicates incomplete model coverage for that design."),
      ("Complete cohort","All paper registry records and libraries remain in the inventory. All 16 original blood-model libraries have one status per model and cell type. AML and unassigned samples retain their labels and projections. The ALL/control endpoint retains the complete original 13-person contrast. If a method abstains, its whole-cohort AUC stays missing."),
      ("Figure 4 contrast","EB50 fractions are evaluated with unpaired, equal-variance, two-sided t tests for all six ALL cases and all seven controls. The raw P values are unadjusted over 17 cell types."),
      ("O-NNLS","The O-NNLS clinical column uses the exact black-dot fractions displayed in Figure 4. The previously reconstructed O-NNLS can differ slightly."),
      ("Clinical laboratory context","https://medlineplus.gov/lab-tests/blood-differential/"),
      ("Blast methodology and sample quality","https://haematologica.org/article/view/12257")
    ],columns=["topic","definition"])
    tables={"summary":findings,"guide":guide,"hospital_identity":identity,"hospital_episodes":episodes,"episode_specimens":links,
       "specimens":spec,"paper_registry":registry,"paper_libraries":libraries,"figure4_source_projections":displayed,"model_coverage":calls,"measurements":labs,"flow_findings":flow,"target_alignment":alignments,"cell_comparisons":clinical_pair_details(alignments,fractions),
       "models":methods,"diagnosis_benchmark":secondary.merge(methods[["method","method_acronym"]],on="method",validate="many_to_one"),
       "donor_scores":donor_scores,"figure4_contrast":contrast,"model_fractions":fractions,"sources":sources}
    persist(tables)
    print(findings.to_string(index=False))
    print("ED diagnosis associations")
    print(secondary[secondary.method=="encoder_decoder"][["design","cases","controls","auc","raw_exact_p"]].to_string(index=False))
    print("Verified original Figure 4 contrasts across all 17 states.")


if __name__=="__main__":
    main()

