"""Replay six frozen estimators on the original and additional blood-model libraries."""
from pathlib import Path
import json
import os
import sys

import numpy as np
import torch

HERE=Path(__file__).resolve().parent
FIG=HERE.parent
PAPER=FIG.parent
S=FIG/"blood_strategies"
ORIGINAL=S/"run_20261128"
VAE=S/"adult_bulk_vae"
sys.path[:0]=[str(S/"scripts"),str(VAE)]
import core
import neural
import run_benchmark as bench
import upstream_methylvi as upstream


def projected_methylvi(data):
    folder=VAE/"run_20261201/upstream_methylvi/final"
    with np.load(folder/"readout.npz",allow_pickle=False) as z:
        readout=dict(z)
    cols=readout["columns"]
    eligible=np.flatnonzero(upstream.eligible(data,cols))
    result=np.full((len(data["sites"]),len(readout["supported"])),np.nan)
    if not len(eligible):return result
    obj=upstream.counts_object(data,cols,readout["regions"],eligible)
    upstream.METHYLVI.setup_mudata(obj,mc_layer="mc",cov_layer="cov",methylation_contexts=["CG"])
    protocol=upstream.PROTOCOL
    model=upstream.METHYLVI(obj,n_hidden=protocol["hidden"],n_latent=protocol["latent"],n_layers=protocol["layers"],likelihood="betabinomial")
    receipt=core.load_json(folder/"completed.json")
    for entry in receipt["outputs"]:
        if Path(entry["path"]).name in {"readout.npz","encoder.pt"}:core.verify(entry)
    model.module.load_state_dict(torch.load(folder/"encoder.pt",map_location="cpu",weights_only=True))
    model.module.eval()
    # scvi keeps this metadata outside the fitted module state dictionary.
    model.is_trained_=True
    latent=model.get_latent_representation(give_mean=True)
    # StandardScaler transforms float32 arrays in place before Ridge.predict.
    z=latent.copy()
    z-=readout["latent_mean"];z/=readout["latent_scale"]
    projection=z@readout["coefficients"].T+readout["intercept"]
    result[eligible]=0
    result[np.ix_(eligible,readout["supported"])]=upstream.simplex(projection.astype(np.float64))
    return result


def main():
    os.umask(0o077)
    torch.set_num_threads(4)
    ref=core.load_references();classes=core.class_list(ref)
    original=core.load_patients()
    app=PAPER/"run_settings/ont_nov2026_pool/state/blood_application/applied.json"
    manifest=core.load_json(app)
    extras={k:[] for k in ("sites","calls","methylated_calls")}
    for sid in manifest["samples"]:
        entry=next(r for r in manifest["measured_inputs"] if Path(r["path"]).parent.name==sid)
        core.verify(entry)
        with np.load(entry["path"],allow_pickle=False) as z:
            for key in extras:extras[key].append(z[key])
    counts={k:np.concatenate([original[k],np.stack(v)]) for k,v in extras.items()}
    samples=list(original["samples"])+manifest["samples"]
    if len(samples)!=len(set(samples)):raise ValueError("Duplicate analysis library")
    fit,_=core.outer_partition(ref,-1)
    stats=core.ReferenceStats(ref,classes,fit)
    panel_dir=ORIGINAL/"models/final"; recipe=core.load_json(panel_dir/"tuning.json")
    with np.load(panel_dir/"encoder_decoder_panel.npz",allow_pickle=False) as z: ix,gate=z["ix"],z["selected"]
    same=core.codex_panel(ref,original,classes,fit)
    offset=core.reproducible_panel(stats,original,recipe["NNLS_platform_offset"]["quota"])
    region=np.unique(np.concatenate((ix,same,offset,gate)))
    data=core.clinical_observations(counts,region)
    panels={k:core.Panel(k,x,stats,region) for k,x in {"same":same,"offset":offset,"ed":ix,"gate":gate}.items()}
    out={}
    for method,key,algorithm in [("NNLS_same_pool","same","nnls"),("NNLS_platform_offset","offset","nnls_calibrated"),
                                 ("encoder_decoder_selected_NNLS","gate","nnls")]:
        out[method]=core.batch_fit(data,panels[key],algorithm,workers=1)["pred"]
    data_ed=core.clinical_observations(counts,ix)
    ed=neural.EncoderDecoder(len(ix),classes)
    ed.load_state_dict(torch.load(panel_dir/"encoder_decoder_targeted.pt",map_location="cpu",weights_only=True))
    out["encoder_decoder_targeted"]=bench.mask_unsupported(neural.predict_encoder_decoder(ed,data_ed,"cpu"),stats.supported,data_ed["sites"])
    b=recipe["BRM"]
    assert b["quota"]==recipe["NNLS_reproducible"]["quota"]==400
    panel=panels["ed"]
    brm=core.batch_fit(data,panel,"brm",workers=1,model=bench.brm_model(panel,b["lam"],b["outlier"],b["temper"]))
    nnls=core.batch_fit(data,panel,"nnls",workers=1)["pred"]
    conc=np.where(brm["concentration"]>0,1+(brm["concentration"]-1)/b["temper"],0)
    ok=np.isfinite(brm["pred"]).all(1)
    hybrid=neural.HybridCorrector(len(classes),2)
    hybrid.load_state_dict(torch.load(panel_dir/"hybrid.pt",map_location="cpu",weights_only=True))
    pred=np.full(brm["pred"].shape,np.nan)
    if ok.any():
        features=(brm["pred"][ok],nnls[ok],conc[ok],brm["regions"][ok],brm["rho"][ok])
        raw=np.where(stats.supported,neural.predict_hybrid(hybrid,features),0)
        pred[ok]=raw/raw.sum(1,keepdims=True)
    out["BRM_NN_hybrid"]=pred
    out["upstream_methylvi"]=projected_methylvi(data_ed)
    with np.load(ORIGINAL/"predictions/final__clinical__measured.npz") as primary, np.load(upstream.RESULT/"final/clinical.npz") as extra:
        np.testing.assert_array_equal(primary["classes"],classes)
        old=original["samples"][primary["mask"]]
        order=[samples.index(s) for s in old]
        for method,value in out.items():
            expected=extra["fractions"] if method=="upstream_methylvi" else primary["pred_"+method]
            np.testing.assert_allclose(value[order],expected,atol=2e-5,rtol=2e-5,equal_nan=True,err_msg=method)
    dst=HERE/"private/frozen_model_replay.npz"
    tmp=dst.with_suffix(".partial.npz")
    np.savez_compressed(tmp,samples=np.asarray(samples),classes=np.asarray(classes),**out)
    tmp.chmod(0o600);tmp.replace(dst)
    print(f"Verified all six models on {len(old)} original libraries and evaluated {len(manifest['samples'])} additional libraries.")


if __name__=="__main__":main()

