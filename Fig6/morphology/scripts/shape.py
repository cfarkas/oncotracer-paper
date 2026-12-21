"""Independent morphology check using cell contours, with no raw brightness or hue features."""
from concurrent.futures import ProcessPoolExecutor
import json
import cv2
import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.preprocessing import RobustScaler
from sklearn.neighbors import NearestNeighbors
from sklearn.decomposition import PCA
from reference import REF, GROUPS, RES, SEED, grayscale

NAMES=list(GROUPS)
cv2.setNumThreads(1)


def contour(grey):
    # Use only the central stained structure. Neighboring cells on a smear
    # should not classify the central cell based on unrelated morphology.
    x=cv2.GaussianBlur(255-grey,(9,9),2)
    t,m=cv2.threshold(x,0,255,cv2.THRESH_BINARY+cv2.THRESH_OTSU)
    blobs=cv2.findContours(m,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_NONE)[0]
    if not blobs:
        return np.zeros(50),False
    def rank(c):
        dist=cv2.pointPolygonTest(c,(63.5,63.5),True)
        return np.log1p(cv2.contourArea(c))-.20*max(-dist,0)
    c=max(blobs,key=rank)
    area=cv2.contourArea(c)
    if area<65 or len(c)<6:
        return np.zeros(50),False
    def measures(c):
        a=max(cv2.contourArea(c),.01)
        perimeter=cv2.arcLength(c,True)
        _,(d,e),_=cv2.minAreaRect(c)
        d,e=sorted((d,e))
        return [4*np.pi*a/max(perimeter**2,1.),d/max(e,1.),
                a/max(cv2.contourArea(cv2.convexHull(c)),1.),a/max(d*e,1.),
                a/max(np.pi*cv2.minEnclosingCircle(c)[1]**2,1.)]
    filled=cv2.drawContours(np.zeros_like(m),[c],0,255,-1)
    a=filled>0
    xx,yy=c[:,0,0],c[:,0,1]
    valid=bool(min(min(xx),min(yy))>0 and max(max(xx),max(yy))<127
               and cv2.pointPolygonTest(c,(63.5,63.5),True)>0 and area>145)
    vals=measures(c)
    pts=np.array(np.where(a)).T
    centre=pts.mean(0)
    radius=(area/np.pi)**.5
    high=max(np.quantile(x[a],.98),t+1)
    for frac in (.25,.5,.75):
        dense=((x>t+(high-t)*frac)&a).astype(np.uint8)
        components=cv2.findContours(dense,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_NONE)[0]
        if not components or dense.sum()<6:
            vals.extend([0]*15)
            continue
        core=max(components,key=cv2.contourArea)
        pos=np.array(np.where(dense)).T
        mass=pos.mean(0)
        distances=np.linalg.norm(pos-centre,axis=1)/radius
        vals.extend(measures(core))
        vals.extend([dense.sum()/a.sum(),cv2.contourArea(core)/area,
                    sum(cv2.contourArea(v)>.02*area for v in components),
                    np.linalg.norm(mass-centre)/radius,
                    np.linalg.norm(pos-mass,axis=1).mean()/radius,
                    np.linalg.norm(pos-mass,axis=1).std()/radius,
                    *np.quantile(distances,[.1,.25,.5,.9])])
    return np.asarray(vals,dtype=np.float32),valid


def transform(crops):
    with ProcessPoolExecutor(5) as ex:
        data=list(ex.map(contour,crops,chunksize=200))
    return np.vstack([v for v,_ in data]),np.asarray([b for _,b in data])


def main():
    x=np.load(REF/"crops.npy",mmap_mode="r")
    features=REF/"shapes.npz"
    if not features.exists():
        f,valid=transform(x)
        np.savez(features,x=f,valid=valid)
    v=np.load(features)
    f,valid=v["x"],v["valid"]
    df=pd.read_table(REF/"labels.tsv")
    y=df.category.values
    fit,cal,test=[valid&(df.split.values==s) for s in ("fit","calibration","test")]
    print("Valid reference contours",fit.sum(),cal.sum(),test.sum(),flush=True)
    from transfer import crop, WIDTHS, domain_separation
    from classifier import pvalues
    assert np.isfinite(f).all()
    clf=ExtraTreesClassifier(n_estimators=400,min_samples_leaf=4,max_features=.45,
                             random_state=SEED,class_weight="balanced",n_jobs=5)
    clf.fit(f[fit],y[fit])
    # Fit and persist the forest only on the external cells.
    import joblib
    joblib.dump(clf,REF/"shape_model.joblib",compress=3)
    pc=clf.predict_proba(f[cal])
    pred=clf.predict(f[test])
    tab=pd.DataFrame(classification_report(y[test],pred,target_names=NAMES,
                                          output_dict=True,zero_division=0)).T
    tab.to_csv(RES/"shape_metrics.tsv",sep="\t")
    pd.DataFrame(confusion_matrix(y[test],pred),index=NAMES,columns=NAMES).to_csv(RES/"shape_confusion.tsv",sep="\t")
    print(tab,flush=True)
    scale=RobustScaler().fit(f[fit])
    def scaled(x):
        return np.clip(scale.transform(x),-6,6)
    nn=NearestNeighbors(n_neighbors=10,n_jobs=4).fit(scaled(f[fit]))
    def distance(a):
        return nn.kneighbors(scaled(a),return_distance=True)[0].mean(1)
    high=np.quantile(distance(f[cal]),.95)
    def check(c):
        prob=clf.predict_proba(c)
        first=prob.argmax(1)
        cset=pvalues(y[cal],pc,prob)>.1
        ok=(cset.sum(1)==1)&(cset.argmax(1)==first)&(first!=7)&(distance(c)<=high)
        return first,np.where(ok,first,-1)
    _,t=check(f[test])
    props={"test_count":int(test.sum()),"supported_singles":int((t>=0).sum()),
           "fraction_correct_among_singles":float(np.mean(t[t>=0]==y[test][t>=0]))}
    sel=pd.read_table(RES/"objects.tsv").query("reason=='retained'").reset_index(drop=True)
    support=[]
    for width in WIDTHS:
        yy=[contour(grayscale(crop(row,width))) for row in sel.itertuples()]
        x=np.vstack([a for a,_ in yy])
        ok=np.asarray([b for _,b in yy])
        if width==250:
            props["domain_auroc"]=domain_separation(scaled(f),scaled(x[ok]),df,test,sel.field[ok])
        first,accepted=check(x)
        support.append(np.where(ok,accepted,-1))
        sel[f"valid_{width}"]=ok
        sel[f"first_{width}"]=[NAMES[k] if o else "Unresolved" for o,k in zip(ok,first)]
        sel[f"distance_{width}"]=distance(x)
    eligible=np.stack(support)
    agree=(eligible==eligible[0]).all(0)&(eligible[0]!=-1)
    sel["review_hint"]=[NAMES[k] if yes else "Unresolved" for k,yes in zip(eligible[0],agree)]
    sel.to_csv(RES/"shape_candidates.tsv",sep="\t",index=False)
    props["hints"]=sel.review_hint.value_counts().to_dict()
    props["n_valid_250"]=int(sel.valid_250.sum())
    print(props,flush=True)
    (RES/"shape_transfer.json").write_text(json.dumps(props,indent=2)+"\n")


if __name__=="__main__":main()
