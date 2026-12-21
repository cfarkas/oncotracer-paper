"""Compare H&E candidates to held-out marrow morphologies with explicit abstention."""
from pathlib import Path
from functools import lru_cache
import hashlib
import json
import numpy as np
import pandas as pd
from PIL import Image
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from classifier import network, DEVICE, predict, support, pvalues, WEIGHTS, NAMES
from reference import REF, BASE, RES, SEED, grayscale

SOURCE=BASE.parent/"raw_data_microscopy"/"LocalStudy6f449086d666035d"/"HE_100x"
WIDTHS=[200,250,300]


@lru_cache(maxsize=2)
def raw(field):
    return np.array(Image.open(SOURCE/f"{field}.tif"))


def crop(row,width):
    size=width//2
    im=raw(int(row.field))
    x,y=int(row.x),int(row.y)
    patch=im[max(0,y-size):y+size,max(0,x-size):x+size]
    if patch.shape[:2]!=(width,width):
        patch=np.pad(patch,[(max(0,size-y),max(0,y+size-len(im))),
                           (max(0,size-x),max(0,x+size-im.shape[1])),(0,0)],constant_values=248)
    return patch


def domain_separation(z,study,df,test,fields):
    # Patient IDs are absent on the reference side. Group by blocks of
    # consecutive file numbers and keep repeat H&E fields in the same fold.
    idx=np.random.default_rng(SEED).choice(np.flatnonzero(test),len(study),replace=False)
    data=np.vstack([z[idx],study])
    labels=np.repeat([0,1],len(study))
    h={r["b"]:r["a"] for r in json.loads((RES/"registration.json").read_text())}
    blocks=[k.split("_")[0]+str((int(k.split("_")[1])-1)//100) for k in df.crop.iloc[idx]]
    blocks+=["he"+str(h.get(f,f)) for f in fields]
    pred=np.zeros(len(labels))
    for tr,te in StratifiedGroupKFold(5,shuffle=True,random_state=SEED).split(data,labels,blocks):
        estimator=make_pipeline(StandardScaler(),LogisticRegression(C=.05,max_iter=1500))
        pred[te]=estimator.fit(data[tr],labels[tr]).predict_proba(data[te])[:,1]
    return float(roc_auc_score(labels,pred))


def main():
    spec=json.loads((RES/"calibration.json").read_text())
    assert spec["weights_sha256"]==hashlib.sha256(WEIGHTS.read_bytes()).hexdigest()
    model=network()
    model.load_state_dict(torch.load(WEIGHTS,map_location=DEVICE,weights_only=True))
    db=np.load(REF/"embeddings.npz")
    z,p=db["features"],db["probability"]
    df=pd.read_table(REF/"labels.tsv")
    cal,fit,test=(df.split.values==s for s in ["calibration","fit","test"])
    y=df.category.values
    sel=pd.read_table(RES/"objects.tsv").query("reason=='retained'").reset_index(drop=True)
    calibration=spec["distance_limit"]
    singles=[]
    details=[]
    for w in WIDTHS:
        x=torch.tensor(np.stack([grayscale(crop(row,w)) for row in sel.itertuples()]))
        prob,feat=predict(model,x)
        dist=support(z[fit],feat)
        conf=pvalues(y[cal],p[cal],prob)
        accepted=conf>spec["calibration_alpha"]
        label=prob.argmax(1)
        match=(dist<=calibration)&(accepted.sum(1)==1)&(label==accepted.argmax(1))&(label!=7)
        singles.append(np.where(match,label,-1))
        sel[f"first_{w}"]=[NAMES[k] for k in label]
        sel[f"distance_{w}"]=dist
        sel[f"supported_{w}"]=dist<=calibration
        sel[f"set_{w}"]=[" / ".join(n for n,v in zip(NAMES,b) if v) for b in accepted]
        if w==250:
            area=domain_separation(z,feat,df,test,sel.field)
            sel["reference_score"]=prob.max(1)
            similarity=feat@z[fit].T
            best=np.flip(similarity.argsort(axis=1)[:,-3:],axis=1)
            for j in range(3):
                sel[f"neighbor_{j+1}"]=df.crop.values[fit][best[:,j]]
            for k,name in enumerate(NAMES):
                sel["score_"+str(k)]=prob[:,k]
        details.append(dict(width=w,supported=int((dist<=calibration).sum()),single=int(match.sum())))
    possible=np.stack(singles)
    valid=np.all(possible==possible[0],axis=0)&(possible[0]>=0)
    sel["review_hint"]=[NAMES[k] if ok else "Unresolved" for k,ok in zip(possible[0],valid)]
    sel["stable_top"]=(sel.first_200==sel.first_250)&(sel.first_250==sel.first_300)
    sel["supported_all"]=sel[[f"supported_{n}" for n in WIDTHS]].all(axis=1)
    sel.to_csv(RES/"culture_candidates.tsv",sep="\t",index=False)
    info=dict(reference_image_test_n=spec["test_n"],culture_objects=len(sel),
              n_fields=sel.field.nunique(),domain_auroc=area,sensitivity=details,
              stable_top=int(sel.stable_top.sum()),supported_all=int(sel.supported_all.sum()),
              hints={k:int(v) for k,v in sel.review_hint.value_counts().items()})
    (RES/"transfer.json").write_text(json.dumps(info,indent=2)+"\n")
    print(info,flush=True)
    print(sel.first_250.value_counts(),flush=True)


if __name__=="__main__":main()
