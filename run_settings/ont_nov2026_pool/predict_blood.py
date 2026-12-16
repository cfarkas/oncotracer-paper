"""Apply the selected blood components and the three frozen reference NNLS fits to measured patients."""
import argparse
import sys
from pathlib import Path
import numpy as np
import torch
from prepare_inputs import OUT, PAPER, SAMPLES, clinical, save, stamp, table

FIG=PAPER/"Fig4"
sys.path[:0]=[str(FIG/"blood_strategies/post_download_refit"),str(FIG/"read_attention")]
import fit
import reference_refit
from fit import core, bench, neural
import calibrate_blood as cal


def encoder(path,ix,classes):
    model=neural.EncoderDecoder(len(ix),classes)
    model.load_state_dict(torch.load(path,weights_only=True,map_location="cpu"))
    model.eval()
    return model


def selected_pair(model,original,stats,ix,classes,base):
    selected=reference_refit.decision()
    panel=original
    if selected and selected["adopted"]:
        actual=Path(selected["calibration_directory"]).parent/"models/final/bayesian_reference.npz"
        with np.load(actual) as z:
            if list(z["classes"])!=classes or not np.array_equal(z["ix"],ix):raise ValueError("Changed marker order")
            panel=bench.FrozenPanel("refit",ix,stats.A[ix],z["supported"],ix)
            panel.A=z["mean"];panel.V=z["variance"];panel.finite=np.isfinite(panel.A).all(1)
        model=encoder(reference_refit.result_path(base/"encoder_decoder.pt"),ix,classes)
    return model,panel


def predict(patient):
    ref=core.load_references()
    classes=core.class_list(ref)
    fold=-1
    train,_=core.outer_partition(ref,fold)
    stats=core.ReferenceStats(ref,classes,train)
    published=cal.vae.load(fit.OBS/"final/panel.npz")
    ix=published["ix"]
    if list(published["classes"])!=classes:raise ValueError("Blood reference state order mismatch")
    original=core.Panel("frozen_markers",ix,stats,ix)
    base=fit.OLD/"models/final"
    model=encoder(base/"encoder_decoder.pt",ix,classes)
    data=core.clinical_observations(patient,ix)
    A,shift,ery=cal.vae.decoder(published,cal.vae.load(cal.OUT/"adult_reference_data.npz"),True)
    prep=cal.vae.encode_data(data,A,model,published["supported"],"cpu",cal.SEED+3)
    vae=cal.vae.BulkVAE(A,shift,published["supported"],ery)
    vae.load_state_dict(torch.load(cal.OUT/"models/final/adult_bulk_vae/weights.pt",weights_only=True,map_location="cpu"))
    pred={"adult_bulk_vae":cal.vae.predict(vae,prep,cal.SEED+2)[0],
          "NNLS_reproducible":core.batch_fit(data,original,"nnls",workers=1)["pred"]}
    model,panel=selected_pair(model,original,stats,ix,classes,base)
    tuning=core.load_json(base/"tuning.json")
    bench.WORKERS=1
    pred["encoder_decoder"],brm=fit.predict(model,data,panel,tuning["BRM"])
    pred["BRM"]=brm["pred"]
    pred[fit.score.CONSENSUS]=fit.score.blood_consensus(pred)
    fit.score.ensembles.add_blends(pred,"final")
    # Repeat the original Figure 4 calculation on the regional beta and unique-CpG counts.
    native=core.codex_module("11_train_refined_models.py","clinical_frozen_nnls_backend")
    fits=[];nregions=[];ncpg=[]
    for item in bench.incumbent_panels(ref,fold,classes,set()):
        idx=item["ix"];supported=item["supported"];a=item["A"][:,supported]
        estimates=[]
        ns=patient["sites"][:,idx];xs=patient["X"][:,idx]
        for x,n in zip(xs,ns):
            value=native.baseline(a,x,n);estimate=np.full(len(classes),np.nan)
            if value is not None:
                estimate[:]=0;estimate[supported]=value
            estimates.append(estimate)
        fits.append(estimates)
        nregions.append((ns>0).sum(axis=1));ncpg.append(ns.sum(axis=1))
    baselines=np.asarray(fits)
    cmp=dict(mean=baselines.mean(0),low=baselines.min(0),high=baselines.max(0),
             regions=np.min(nregions,axis=0),cpgs=np.min(ncpg,axis=0))
    return classes,pred,brm,cmp


def check_original():
    patient=core.load_patients()
    c,p,b,cmp=predict(patient)
    archived=fit.archive(reference_refit.result_path(fit.OLD/"predictions/final__clinical__measured.npz"))
    for m in ("encoder_decoder","BRM","NNLS_reproducible"):
        np.testing.assert_allclose(p[m][archived["mask"]],archived["pred_"+m],atol=2e-6,rtol=2e-6)
    adult=fit.archive(cal.OUT/"predictions/final__clinical.npz")
    np.testing.assert_allclose(p["adult_bulk_vae"][adult["mask"]],adult["pred_adult_bulk_vae"],atol=2e-6,rtol=2e-6)
    rows={(r["sample"],r["cell_type"]):r for r in core.read_tsv(fit.OLD/"publication/incumbent/patient_projections.tsv")}
    for i,s in enumerate(patient["samples"]):
        for j,k in enumerate(c):
            for key,col in (("mean","nnls_fraction"),("low","nnls_reference_fit_min"),("high","nnls_reference_fit_max")):
                np.testing.assert_allclose(cmp[key][i,j],float(rows[s,k][col]),atol=2e-7)
    print("Verified patient-level replay of all four blood components and the frozen Figure 4 NNLS fits.",flush=True)


def build():
    registry=clinical()
    ids=[s for s in SAMPLES if registry[s]["domain"]=="blood"]
    sources=[OUT/"features"/s/"blood_features.npz" for s in ids]
    dataset={}
    for k in ("X","sites","calls","methylated_calls"):
        vals=[]
        for f in sources:
            with np.load(f) as z:vals.append(z[k])
        dataset[k]=np.stack(vals)
    classes,pred,b,old=predict(dataset)
    folder=OUT/"blood_application";folder.mkdir(exist_ok=True)
    file=folder/"predictions.npz";temp=file.with_suffix(".building.npz")
    np.savez_compressed(temp,samples=np.array(ids),classes=np.array(classes),brm_regions=b["regions"],
        observed_regions=(dataset["sites"]>0).sum(1),observed_cpgs=dataset["sites"].sum(1),
        **{"pred_"+k:v for k,v in pred.items()})
    temp.replace(file)
    rows=[]
    for i,s in enumerate(ids):
        for j,c in enumerate(classes):
            rows.append(dict(sample=s,cell_type=c,training_parent=core.FINE_PARENT[c],
                nnls_fraction=old["mean"][i,j],nnls_reference_fit_min=old["low"][i,j],
                nnls_reference_fit_max=old["high"][i,j],observed_regions_min=old["regions"][i],
                observed_CpGs_min=old["cpgs"][i],nnls_supported=False))
    table(folder/"original_nnls_application.tsv",rows)
    save(folder/"applied.json",dict(samples=ids,measured_inputs=[stamp(p) for p in sources],
         method_decision=reference_refit.decision(),outputs=[stamp(file),stamp(folder/"original_nnls_application.tsv")],
         patient_cell_counts_known=False))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument("--check-original",action="store_true")
    args=parser.parse_args()
    torch.set_num_threads(2)
    if args.check_original:check_original()
    else:build()
