"""Locate stained objects in the culture and check field repeats before classification."""
from pathlib import Path
from itertools import combinations
import hashlib
import json
import cv2
from PIL import Image
import numpy as np
import pandas as pd
import torch
from cellpose import models

HERE=Path(__file__).resolve().parents[1]
ROOT=HERE.parent/"raw_data_microscopy"/"LocalStudy6f449086d666035d"
RES=HERE/"results"
cv2.setNumThreads(2)


def load(n):
    return np.array(Image.open(ROOT/"HE_100x"/f"{n}.tif"))


def matches(scans):
    # Register only near-identical fields. Keep a record of any removed overlap.
    sift=cv2.SIFT_create(nfeatures=450)
    points={}
    for n in scans:
        image=load(n)[:,:,1].copy()
        k,d=sift.detectAndCompute(image,None)
        if d is not None and len(k)>4:
            points[n]=(np.float32([i.pt for i in k]),d)
    matcher=cv2.BFMatcher()
    for a,b in combinations(points,2):
        sa,da=points[a];sb,db=points[b]
        pairs=[p for p,q in matcher.knnMatch(da,db,k=2) if p.distance<.69*q.distance]
        if len(pairs)<10:
            continue
        u,v=np.float32([(sa[p.queryIdx],sb[p.trainIdx]) for p in pairs]).transpose(1,0,2)
        mat,inliers=cv2.estimateAffinePartial2D(u.copy(),v.copy(),ransacReprojThreshold=5)
        if mat is None or inliers.sum()<10 or not .94<np.linalg.norm(mat[0,:2])<1.06:
            continue
        covered=u[inliers.ravel()==1]
        if np.linalg.norm(np.ptp(covered,axis=0)) < 175: continue
        yield a,b,mat,int(inliers.sum())


def main():
    scans=sorted(int(p.stem) for p in (ROOT/"HE_100x").glob("*.tif"))
    assert len(scans)==49
    hashes=json.loads((ROOT/"he_manifest.json").read_text())
    for entry in hashes:
        assert hashlib.sha256((ROOT/"HE_100x"/entry["file"]).read_bytes()).hexdigest()==entry["sha256"]
    registrations=list(matches(scans))
    print('Field repeats',[(a,b,n) for a,b,_,n in registrations],flush=True)
    (RES/"registration.json").write_text(json.dumps([dict(a=a,b=b,transform=m.tolist(),support=k)
                                               for a,b,m,k in registrations],indent=2)+"\n")
    torch.manual_seed(180217)
    model=models.CellposeModel(gpu=torch.cuda.is_available(),pretrained_model=str(Path.home()/".cellpose/models/cpsam_v2"))
    masks={}
    result=[]
    for n in scans:
        rgb=load(n)
        # Segment at reduced resolution only. Model inputs come from original pixels.
        small=cv2.resize(255-rgb[:,:,1],(409,272),interpolation=cv2.INTER_AREA)
        mask,*_=model.eval(small,normalize=True,cellprob_threshold=0,flow_threshold=.4,min_size=50)
        masks[str(n)]=mask.astype(np.uint16)
        for label in range(1,mask.max()+1):
            yy,xx=np.where(mask==label)
            if not len(xx):continue
            area=16*len(xx)
            x,y=[int(round((a.mean()+.5)*4-.5)) for a in (xx,yy)]
            dia=(4*area/np.pi)**.5
            touch=min(xx.min(),yy.min(),408-xx.max(),271-yy.max())<=1
            edge=touch or min(x,y,1635-x,1087-y)<100
            reason='edge' if edge else ('size' if not 60<=dia<=265 else 'retained')
            result.append(dict(field=n,object_id=label,x=x,y=y,diameter_px=dia,reason=reason))
    d=pd.DataFrame(result)
    for a,b,mat,_ in registrations:
        first=d[(d.field==a)&d.reason.eq('retained')]
        second=d[d.field==b]
        v=np.c_[first.x,first.y,np.ones(len(first))]@mat.T
        if not len(v) or second.empty: continue
        delta=np.linalg.norm(second[['x','y']].to_numpy()[:,None]-v[None],axis=2).min(1)
        d.loc[second.index[delta<60],"reason"]="repeat"
    d['id']=[f"H{n:02d}-{l:02d}" for n,l in zip(d.field,d.object_id)]
    print(d.reason.value_counts(),flush=True)
    d.to_csv(RES/"objects.tsv",sep="\t",index=False)
    np.savez_compressed(RES/"he_masks.npz",**masks)


if __name__=="__main__":main()
