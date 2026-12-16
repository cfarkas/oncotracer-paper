"""Compare native combined and separated site measurements across held-out cortical donors."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from scipy.optimize import nnls
from torch import nn
from torch.nn import functional as F

from prepare_patterns import HERE, INPUT, read_table, sha, write_json, write_table
from prepare_native_sites import DEST

RULE=json.loads((HERE/'native_protocol.json').read_text())


def panel(fold):
    held=set(RULE['folds'][fold-1])
    profiles={}
    for r in read_table(INPUT/'native_site_sources.tsv'):
        table=np.load(DEST/(r['sample']+'.npz'))['counts']
        profiles[r['donor'],r['cell']]={(int(ch),int(pos)):np.array([n,m,h]) for ch,pos,n,m,h in table}
    classes=sorted({c for d,c in profiles})
    fitting=sorted(k for k in profiles if k[0] not in held)
    coords=sorted(set.intersection(*(set(profiles[k]) for k in fitting)))
    depth=np.array([[profiles[k][p] for p in coords] for k in fitting])
    coords=np.array(coords);ok=depth[:,:,0].min(0)>=4
    data=depth[:,ok];coords=coords[ok]
    beta=data[:,:,1:]/data[:,:,:1]
    A=np.stack([beta[[k[1]==c for k in fitting]].mean(0) for c in classes])
    difference=A[0]-A[1]
    score=np.maximum(np.abs(difference).max(1),np.abs(difference.sum(1)))
    selected=[]
    for chrom in range(1,13):
        possible=np.flatnonzero(coords[:,0]==chrom)
        selected.extend(possible[np.argsort(-score[possible],kind='stable')[:8]])
    selected=np.sort(selected)
    positions=coords[selected]; A=A[:,selected].astype('f4')
    if len(positions)<48: raise ValueError(('Sparse native panel',len(positions)))
    counts={k:np.array([q.get(tuple(p),[0,0,0]) for p in positions]) for k,q in profiles.items()}
    return classes,held,positions,counts,A


def mixtures(classes,donors,counts,n,seed):
    rng=np.random.default_rng(seed)
    s=len(next(iter(counts.values())))
    y=np.zeros((n,2),'f4')
    raw=np.zeros((n,s,3),'f4')
    for i in range(n):
        keys=[(rng.choice(sorted(d for d,t in counts if t==c and d in donors)),c) for c in classes]
        da,db=[counts[k] for k in keys]
        loc=np.flatnonzero((da[:,0]>0)&(db[:,0]>0))
        selected=rng.choice(loc,48,replace=False)
        prob=(i%2) if i%4<2 else rng.beta(.75,.75)
        membership=rng.random((48,4))<prob
        y[i]=[membership.mean(),1-membership.mean()]
        u=rng.random((48,4))
        pair=[]
        for d in (da,db):
            q=d[selected,1:]/d[selected,:1]
            pair.append(np.where(u<q[:,:1],1,np.where(u<q.sum(1,keepdims=True),2,0)))
        call=np.where(membership,pair[0],pair[1])
        raw[i,selected]=np.stack([(call==v).sum(1) for v in (0,1,2)],1)
    return torch.from_numpy(y),torch.from_numpy(raw)


class SiteAttention(nn.Module):
    def __init__(self,sites):
        super().__init__()
        self.location=nn.Embedding(sites,16)
        self.input=nn.Linear(2,16)
        self.context=nn.TransformerEncoderLayer(16,2,32,dropout=0.,batch_first=True,activation='gelu')
        self.readout=nn.Sequential(nn.Linear(16,16),nn.GELU(),nn.Linear(16,2))

    def forward(self,raw,separate):
        covered=raw.sum(-1)>0
        idx=covered.nonzero(as_tuple=True)[1].reshape(len(raw),-1)
        c=raw[torch.arange(len(raw))[:,None],idx]/4
        mh=c[:,:,1:].sum(-1)
        channels=torch.stack([mh,c[:,:,2] if separate else torch.zeros_like(mh)],-1)
        features=self.input(channels)+self.location(idx)
        h=self.context(features)
        return self.readout(h.mean(1)).softmax(1),idx,channels


def fit(method,seed,A,data,output):
    torch.manual_seed(seed); rng=np.random.default_rng(seed)
    separate=method.endswith('_separate')
    net=SiteAttention(A.shape[1]); opt=torch.optim.AdamW(net.parameters(),lr=.003,weight_decay=.002)
    ref=torch.from_numpy(A)
    curve=[];tr,cal,test=data
    def step(dataset,indices):
        y,raw=[x[indices] for x in dataset]
        q,idx,channels=net(raw,separate)
        profile=torch.einsum('bc,csd->bsd',q,ref)[torch.arange(len(y))[:,None],idx]
        recon=(profile.sum(-1)-channels[:,:,0]).square().mean()
        if separate:recon=(recon+(profile[:,:,1]-channels[:,:,1]).square().mean())/2
        loss=-(y*torch.log(q.clamp_min(1.e-8))).sum(1).mean()+.8*recon
        return loss,50*(q-y).abs().sum(1).mean(),q
    for epoch in range(1,RULE['epochs']+1):
        net.train();losses=[];errors=[]
        for ix in np.array_split(rng.permutation(len(tr[0])),len(tr[0])//32):
            loss,tv,_=step(tr,ix);opt.zero_grad();loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),3.);opt.step()
            losses.append(loss.item());errors.append(tv.item())
        net.eval()
        with torch.no_grad():v=step(cal,slice(None))[1].item()
        curve.append(dict(epoch=epoch,training_loss=np.mean(losses),training_TV_pp=np.mean(errors),validation_TV_pp=v))
    with torch.no_grad():p=step(test,slice(None))[2].numpy()
    torch.save(dict(method=method,seed=seed,state_dict=net.state_dict(),sites=A.shape[1]),output)
    return p,curve


def run(fold):
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    cls,held,sites,counts,A=panel(fold)
    donors={d for d,c in counts}-held
    base=70071+fold*491
    data=[mixtures(cls,d,counts,n,base+i) for i,(d,n) in enumerate(zip([donors,donors,held],RULE['cases']))]
    tag=f'Native_fold{fold}';out=HERE/'models'/tag;out.mkdir(exist_ok=True)
    np.savez_compressed(out/'panel.npz',classes=cls,regions=sites,reference=A)
    y,raw=(i.numpy() for i in data[-1]);res=dict(truth=y,classes=cls,regions=sites,seed=RULE['seeds'])
    curves=[]
    for method in RULE['controls']:
        split=method.endswith('_separate');pred=[]
        for v in raw:
            observed=v.sum(1)>0; measured=v[observed,1:]/4
            ref=A[:,observed]
            X=ref.reshape(2,-1).T if split else ref.sum(-1).T
            b=measured.ravel() if split else measured.sum(1)
            w,_=nnls(X,b,maxiter=500);pred.append(w/w.sum() if w.sum() else [np.nan]*2)
        res[method]=pred
    for method in RULE['fits']:
        preds=[]
        for seed in RULE['seeds']:
            p,c=fit(method,seed,A,data,out/f'{method}_{seed}.pt');preds.append(p)
            curves.extend(dict(tissue='Native',fold=fold,method=method,seed=seed,**row) for row in c)
        res[method]=np.stack(preds)
    np.savez_compressed(HERE/'predictions'/(tag+'.npz'),**res)
    write_table(HERE/'source_data'/(tag+'_curves.tsv'),curves)
    write_json(out/'fit.json',dict(tissue='Native',fold=fold,fit_donors=sorted(donors),test_donors=sorted(held),
        independent_by_donor=True,classes=cls,sites=len(sites),case_counts=RULE['cases'],epochs=RULE['epochs'],
        model_seeds=RULE['seeds'],mixture_seeds=[base+i for i in range(3)],calls_per_case=192,
        protocol=sha(HERE/'native_protocol.json'),implementation=sha(Path(__file__)),
        measured_channels='per-site 5mC and 5hmC',samples={r['sample']:sha(DEST/(r['sample']+'.npz')) for r in read_table(INPUT/'native_site_sources.tsv')}))
    print('Completed',tag,A.shape,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('fold',type=int,choices=(1,2,3));run(p.parse_args().fold)
