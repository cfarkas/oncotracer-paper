"""Train a grayscale morphology classifier on external marrow cells only."""
import json
import random
from pathlib import Path
import hashlib
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F
from torchvision.models import resnet18
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from sklearn.neighbors import NearestNeighbors
from reference import BASE, REF, RES, SEED, GROUPS, SIZE

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
WEIGHTS = BASE/"model.pt"
NAMES = list(GROUPS)
BATCH = 192
# Reduce influence of nearby cells surrounding the reference object.
axis = torch.linspace(-1,1,SIZE,device=DEVICE)
radius = (axis[None,:].square()+axis[:,None].square()).sqrt()
fade = ((1.06-radius)/.26).clip(0,1)


def network(pretrained=False):
    model = resnet18(weights=None)
    if pretrained:
        path=Path.home()/".cache/torch/hub/checkpoints/resnet18-f37072fd.pth"
        assert hashlib.sha256(path.read_bytes()).hexdigest()=="f37072fd47e89c5e827621c5baffa7500819f7896bbacec160b1a16c560e07ec"
        model.load_state_dict(torch.load(path,map_location="cpu",weights_only=True))
    model.fc = nn.Linear(model.fc.in_features, len(NAMES))
    return model.to(DEVICE,memory_format=torch.channels_last)


def transform(images, randomize=False):
    x=images.to(DEVICE).float()[:,None]/255
    if randomize:
        # Vary apparent magnification, rotation, contrast, focus and centering.
        n=len(x)
        r=torch.rand(n,8,device=DEVICE)
        angle=r[:,0]*6.283185
        scale=.76+.5*r[:,1]
        flip=torch.sign(r[:,2]-.5)
        s,c=angle.sin()*scale,angle.cos()*scale
        affine=torch.stack((c*flip,-s,(r[:,3]-.5)*.21,s*flip,c,(r[:,4]-.5)*.21),1).view(n,2,3)
        x=F.grid_sample(x,F.affine_grid(affine,x.size(),align_corners=False),
                        padding_mode='border',align_corners=False)
        x=x.clip(0,1).pow(.65+r[:,5,None,None,None]*.8)
        blur=r[:,6,None,None,None]*.92
        x=x*(1-blur)+F.avg_pool2d(x,5,1,2,count_include_pad=False)*blur
        x=(x+torch.randn_like(x)*r[:,7,None,None,None]*.03).clip(0,1)
    x=((x*fade+(1-fade)*.9)-.5)/.25
    return x.expand(-1,3,-1,-1).contiguous(memory_format=torch.channels_last)


@torch.inference_mode()
def predict(model, crops):
    model.eval()
    enc=nn.Sequential(*list(model.children())[:-1])
    probs,features=[],[]
    for block in torch.split(crops,BATCH):
        x=transform(block)
        feats=[];scores=[]
        # Average orientations for a single cell, never count rotations as samples.
        for k in range(4):
            embedding=enc(torch.rot90(x,k,(-2,-1))).flatten(1)
            feats.append(embedding)
            scores.append(model.fc(embedding))
        probs.append(torch.stack(scores).mean(0).softmax(1).cpu().numpy())
        features.append(F.normalize(torch.stack(feats).mean(0)).cpu().numpy())
    return np.vstack(probs),np.vstack(features)


def summarize(y,p):
    report=classification_report(y,p.argmax(1),labels=range(len(NAMES)),target_names=NAMES,
                                 output_dict=True,zero_division=0)
    return pd.DataFrame(report).T


def fit(model,crops,y,split):
    opt=torch.optim.AdamW([{'params':list(model.parameters())[:-2],'lr':.00018},
                            {'params':model.fc.parameters(),'lr':.0013}],weight_decay=.003)
    epochs=12
    schedule=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=epochs)
    train=np.flatnonzero(split=="fit")
    val=np.flatnonzero(split=="tune")
    target=torch.tensor(y,dtype=torch.long,device=DEVICE)
    history=[]
    best=-1
    for epoch in range(1,epochs+1):
        model.train()
        loss_total=0
        for idx in torch.tensor(train)[torch.randperm(len(train))].split(BATCH):
            x=transform(crops[idx],True)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type=DEVICE,dtype=torch.bfloat16,enabled=DEVICE=="cuda"):
                loss=F.cross_entropy(model(x), target[idx.to(DEVICE)],label_smoothing=.035)
            loss.backward()
            opt.step()
            loss_total+=loss.item()*len(idx)
        schedule.step()
        p,_=predict(model,crops[val])
        f1=f1_score(y[val],p.argmax(1),average="macro")
        history.append([epoch,loss_total/len(train),f1])
        print('Epoch',epoch,'tuning macro F1',round(f1,4),flush=True)
        if f1>best:
            best=f1
            torch.save(model.state_dict(),WEIGHTS)
        pd.DataFrame(history,columns=["epoch","fit_loss","tuning_macro_f1"]).to_csv(RES/"training.tsv",sep="\t",index=False)


def support(train_x,x):
    # Average Euclidean distance of normalized penultimate features to 10 references.
    # Chunk on GPU so distance calculations stay bounded even for a large cohort.
    train=torch.as_tensor(train_x, device=DEVICE)
    d=[]
    for batch in torch.as_tensor(x,device=DEVICE).split(256):
        vals=torch.cdist(batch,train).topk(10,largest=False)
        d.append(vals.values.mean(1).cpu().numpy())
    return np.concatenate(d)


def pvalues(cal_y,cal_p,p):
    # Split-conformal label sets calibrated by true reference class. There is
    # no coverage guarantee for the cultured H&E cells under stain shift.
    return np.stack([(np.sum(cal_p[cal_y==k,k,None] <= p[None,:,k],axis=0)+1)/
                     (np.sum(cal_y==k)+1) for k in range(len(NAMES))],axis=1)


def main():
    torch.manual_seed(SEED)
    torch.set_num_threads(4)
    torch.backends.cudnn.benchmark=False
    np.random.seed(SEED);random.seed(SEED)
    df=pd.read_table(REF/"labels.tsv")
    x=torch.from_numpy(np.load(REF/"crops.npy"))
    y,split=df.category.values,df.split.values
    model=network(True)
    fit(model,x,y,split)
    model.load_state_dict(torch.load(WEIGHTS,map_location=DEVICE,weights_only=True))
    print("Computing saved embeddings...",flush=True)
    p,features=predict(model,x)
    np.savez(REF/"embeddings.npz",features=features,probability=p)
    test=split=="test"
    cal=split=="calibration"
    scores=summarize(y[test],p[test])
    print(scores,flush=True)
    scores.to_csv(RES/"reference_metrics.tsv",sep="\t")
    cm=confusion_matrix(y[test],p[test].argmax(1))
    pd.DataFrame(cm,index=NAMES,columns=NAMES).to_csv(RES/"confusion.tsv",sep="\t")
    distances=support(features[split=="fit"],features)
    np.save(REF/"distance.npy",distances)
    dmax=float(np.quantile(distances[cal],.95))
    sets=pvalues(y[cal],p[cal],p[test])>.1
    keep=(sets.sum(1)==1)&(distances[test]<=dmax)&(sets.argmax(1)<7)
    report=dict(distance_limit=dmax,calibration_alpha=.1,test_n=int(test.sum()),
                correct_in_set=float(np.mean(sets[np.arange(test.sum()),y[test]])),
                singleton_supported_n=int(keep.sum()),singleton_supported_accuracy=float(
                    np.mean(sets[keep].argmax(1)==y[test][keep])),torch=str(torch.__version__),
                categories=NAMES,seed=SEED,weights_sha256=hashlib.sha256(WEIGHTS.read_bytes()).hexdigest())
    (RES/"calibration.json").write_text(json.dumps(report,indent=2)+"\n")
    print(report,flush=True)


if __name__=="__main__":
    main()
