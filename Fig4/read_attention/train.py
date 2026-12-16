"""Compare linked-CpG encoders and a regional NNLS on the same known mixtures."""
import argparse
import json
import os
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from scipy.optimize import nnls
from torch import nn
from torch.nn import functional as F

from prepare_patterns import HERE, CACHE, INPUT, read_table, write_json, write_table, sha

PROTOCOL = json.loads((HERE / 'protocol.json').read_text())
SEEDS = PROTOCOL['planned_seeds']
METHODS = PROTOCOL['fits'][:3]
# The same subject can contribute several sorted populations and several brain regions.
FOLDS = {'Blood': [('49','60'),('51','65'),('54','67')],
         'CNS': [('ND416','KE42','ND273'),('ND417','ND264','KE41'),('ND419','ND418')]}
REGIONS, WIDTH, MOLECULES, EPOCHS = 96, 16, 128, 16
BITS = np.arange(WIDTH)
POPCOUNT = np.unpackbits(np.arange(65536,dtype='<u2').view('u1').reshape(-1,2),axis=1).sum(1).astype('f4')


def panel(rows, fold, tissue, cache=CACHE, folds=None):
    by_group = defaultdict(list)
    for row in rows:
        if row['tissue']==tissue:
            by_group[row['cell'],row['donor']].append(row['sample'])
    classes = sorted({c for c,d in by_group})
    folds = FOLDS[tissue] if folds is None else folds
    held = set(folds[fold-1])
    assert {d for c,d in by_group} == set(sum((list(x) for x in folds), []))
    size = len(read_table(INPUT / 'windows.tsv'))
    reads, means, covers = {}, {}, {}
    for key, samples in sorted(by_group.items()):
        a = np.concatenate([np.load(cache / (s+'.npz'))['reads'] for s in samples])
        read_id, calls, methyl = a[:,:3].T
        if a.shape[1]==4:
            assert not (methyl & a[:,3]).any()
            methyl = methyl | a[:,3]
        total = np.bincount(read_id, weights=POPCOUNT[calls], minlength=size)
        pos = np.bincount(read_id, weights=POPCOUNT[methyl], minlength=size)
        reads[key] = a
        means[key] = np.divide(pos,total,out=np.zeros(size),where=total>0)
        covers[key] = total
    A, support = [], []
    for cell in classes:
        fitting = [k for k in means if k[0]==cell and k[1] not in held]
        m, n = np.array([means[k] for k in fitting]), np.array([covers[k] for k in fitting])
        good = n >= 10
        A.append(np.divide((m*good).sum(0), good.sum(0), out=np.full(size,.5), where=good.sum(0)>0))
        support.append(good.mean(0))
    A = np.array(A)
    abundance = np.array(support).min(0)
    score = np.ptp(A,axis=0)*abundance
    score[abundance < .5] = -np.inf
    selected = np.sort(np.argsort(-score,kind='stable')[:REGIONS])
    assert np.isfinite(score[selected]).all()
    bank = {}
    # Encode physical CpG calls, then sample actual patterns preserving multiplicity.
    for key, a in reads.items():
        order = np.argsort(a[:,0], kind='stable')
        region, observed, modified = a[order,:3].T
        signatures=observed.astype(np.int64) | (modified.astype(np.int64)<<16)
        if a.shape[1]==4: signatures |= a[order,3].astype(np.int64)<<32
        lo, hi = np.searchsorted(region,selected), np.searchsorted(region,selected+1)
        bank[key] = [signatures[i:j] for i,j in zip(lo,hi)]
    return classes, held, selected, A[:,selected].astype('f4'), bank


def mixtures(classes, donors, bank, n, seed):
    rng = np.random.default_rng(seed)
    K = len(classes)
    regions = np.empty((n,MOLECULES),np.int64)
    codes = np.empty_like(regions)
    truth = np.zeros((n,K), 'f4')
    for i in range(n):
        if i % 5 == 0:
            active = rng.choice(K,1,replace=False)
        elif i % 5 == 1:
            active = np.arange(K)
        else:
            active = rng.choice(K,rng.integers(1,K)+1,replace=False)
        prob = rng.dirichlet(np.full(len(active),.8))
        identities = rng.choice(active,MOLECULES,p=prob)
        truth[i] = np.bincount(identities,minlength=K)/MOLECULES
        keys = [(cell,rng.choice(sorted(d for c,d in bank if c==cell and d in donors))) for cell in classes]
        # Availability uses every cell type, regardless of actual mixture composition.
        shared = np.flatnonzero(np.all([[len(x)>0 for x in bank[k]] for k in keys],axis=0))
        if len(shared)<REGIONS//2:
            raise ValueError(('Insufficient common windows',keys,len(shared)))
        regions[i] = rng.choice(shared,MOLECULES)
        codes[i] = [bank[keys[k]][r][rng.integers(len(bank[keys[k]][r]))] for k,r in zip(identities,regions[i])]
    return truth,regions,codes


def package(parts):
    signatures, inverse = np.unique(np.concatenate([p[2].ravel() for p in parts]),return_inverse=True)
    # Vocabulary is a reversible bit-pattern lookup, independent of labels or frequencies.
    called = ((signatures[:,None] >> BITS) & 1).astype(bool)
    methyl = (((signatures[:,None] >> (16+BITS)) & 1) > 0)
    hydroxy = (((signatures[:,None] >> (32+BITS)) & 1) > 0)
    assert not (methyl & hydroxy).any() and not ((methyl|hydroxy)&~called).any()
    state = np.where(called, 1+methyl.astype(int)+2*hydroxy.astype(int), 0)
    counts = np.stack([called.sum(1)/16,(methyl|hydroxy).sum(1)/16,(methyl|hydroxy).sum(1)/called.sum(1)],1).astype('f4')
    data, offset = [], 0
    for truth, regions, raw in parts:
        m = raw.size
        ids = inverse[offset:offset+m].reshape(raw.shape)
        offset += m
        base = regions + REGIONS*np.arange(len(truth))[:,None]
        n = np.bincount(base.ravel(), weights=called.sum(1)[ids].ravel(),minlength=len(truth)*REGIONS).reshape(-1,REGIONS)
        k = np.bincount(base.ravel(), weights=(methyl|hydroxy).sum(1)[ids].ravel(),minlength=n.size).reshape(n.shape)
        beta = np.divide(k,n,out=np.full_like(n,.5),where=n>0).astype('f4')
        features = np.concatenate([beta-.5,np.log1p(n)/4,n>0],axis=1).astype('f4')
        data.append(tuple(torch.as_tensor(a) for a in (truth,features,regions,ids,beta,n.astype('f4'))))
    return signatures, torch.as_tensor(state), torch.as_tensor(counts), data


class CompositionEncoder(nn.Module):
    """Encode regional measurements plus optional molecule evidence; decode to observed methylation."""
    def __init__(self, method, reference):
        super().__init__()
        self.method = method
        self.register_buffer('ref',torch.as_tensor(reference))
        self.regional = nn.Sequential(nn.Linear(REGIONS*3,96),nn.LayerNorm(96),nn.GELU(),nn.Linear(96,32),nn.GELU())
        if method == 'read_counts':
            self.read = nn.Sequential(nn.Linear(3,16),nn.GELU(),nn.Linear(16,16))
        if method.startswith('attention'):
            self.states = nn.Embedding(4 if method=='attention_separate' else 3,16,padding_idx=0)
            self.pos = nn.Parameter(torch.randn(WIDTH,16)*.15)
            self.qkv = nn.Linear(16,48)
            self.out = nn.Linear(16,16)
            self.norm = nn.LayerNorm(16)
            self.ff = nn.Sequential(nn.Linear(16,32),nn.GELU(),nn.Linear(32,16))
            self.ff_norm = nn.LayerNorm(16)
        if method != 'regional_encoder':
            self.window = nn.Embedding(REGIONS,16)
        self.head = nn.Linear(32 if method=='regional_encoder' else 48,len(reference))

    def encode_patterns(self, pattern_states):
        valid = pattern_states!=0
        if self.method=='attention_combined':
            pattern_states = torch.clamp(pattern_states,max=2)
        emb = self.states(pattern_states)+self.pos
        q,k,v = [z.reshape(len(emb),WIDTH,2,8).transpose(1,2) for z in self.qkv(emb).chunk(3,dim=-1)]
        heads = F.scaled_dot_product_attention(q,k,v,attn_mask=valid[:,None,None,:])
        hidden = self.norm(emb+self.out(heads.transpose(1,2).reshape_as(emb)))
        hidden = self.ff_norm(hidden+self.ff(hidden))
        return (hidden*valid[:,:,None]).sum(1)/valid.sum(1,keepdim=True)

    def forward(self, features, regions, ids, states, counts):
        h = self.regional(features)
        if self.method != 'regional_encoder':
            unique, back = torch.unique(ids,return_inverse=True)
            u = self.read(counts[unique]) if self.method=='read_counts' else self.encode_patterns(states[unique])
            reads = u[back] * self.window(regions)
            h = torch.cat([h, reads.mean(1)],1)
        fractions = self.head(h).softmax(1)
        return fractions, fractions @ self.ref


def fit(method, seed, reference, states, counts, data, out):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = CompositionEncoder(method,reference)
    optimizer = torch.optim.AdamW(model.parameters(),lr=.002,weight_decay=.002)
    train, validation, test = data
    curves = []
    def visit(dataset, indices):
        y,x,r,p,b,n = [a[indices] for a in dataset]
        frac, reconstructed = model(x,r,p,states,counts)
        ce = -(y*torch.log(frac.clamp(min=1.e-8))).sum(1).mean()
        recon = ((reconstructed-b).square()*n).sum()/n.sum()
        return ce+.8*recon, (frac-y).abs().sum(1).mean()*50, frac
    for epoch in range(1,EPOCHS+1):
        model.train()
        total_loss, total_tv = 0.,0.
        for idx in np.array_split(rng.permutation(len(train[0])),len(train[0])//32):
            loss, tv, _ = visit(train,idx)
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),3.)
            optimizer.step()
            total_loss+=loss.item()*len(idx)
            total_tv+=tv.item()*len(idx)
        model.eval()
        with torch.no_grad():
            vals = [visit(validation,idx) for idx in np.array_split(np.arange(len(validation[0])),4)]
        curves.append(dict(epoch=epoch,training_loss=total_loss/len(train[0]),training_TV_pp=total_tv/len(train[0]),
                           validation_TV_pp=np.mean([v[1].item() for v in vals])))
    with torch.no_grad():
        pred=torch.cat([visit(test,idx)[2] for idx in np.array_split(np.arange(len(test[0])),6)]).numpy()
    torch.save(dict(method=method,reference=reference.tolist(),state_dict=model.state_dict(),seed=seed),out)
    return pred,curves


def run(tissue,fold,native_run=None):
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    root=Path(native_run).resolve() if native_run else HERE
    cache=root/'inputs' if native_run else CACHE
    rows=read_table((cache if native_run else INPUT)/'molecule_sources.tsv')
    folds=None
    if native_run:
        if root==HERE:raise ValueError('Use a dedicated output directory for a new native cohort')
        cohort=[r for r in rows if r['tissue']==tissue]
        if any(r.get('chemistry')!='joint native 5mC and 5hmC' for r in cohort):raise ValueError('Two measured native channels are required')
        folds=[{r['donor'] for r in cohort if r['fold']==str(i)} for i in (1,2,3)]
        if not cohort or sum(map(len,folds))!=len(set.union(*folds)):raise ValueError('Overlapping donor assignments')
        for cell in {r['cell'] for r in cohort}:
            if not all(any(r['cell']==cell and r['donor'] in d for r in cohort) for d in folds):
                raise ValueError(('Each cell type needs test donors in each fold',cell))
    for name in ('models','predictions','source_data'):(root/name).mkdir(exist_ok=True)
    classes,held,selected,ref,bank=panel(rows,fold,tissue,cache,folds)
    training={d for c,d in bank}-held
    tag=f'{tissue}_fold{fold}'
    base=18000+fold*173+(1000 if tissue=='CNS' else 0)
    sizes=(768,128,240)
    parts=[mixtures(classes,donors,bank,n,base+j) for j,(donors,n) in enumerate(zip([training,training,held],sizes))]
    signatures,states,counts,data=package(parts)
    t=data[-1]
    b,n=t[-2].numpy(),t[-1].numpy()
    fits=[]
    for beta,cov in zip(b,n):
        weight=np.sqrt(cov)
        a,_=nnls(ref.T*weight[:,None],beta*weight,maxiter=500)
        fits.append(a/a.sum() if a.sum()>0 else np.full(len(a),np.nan))
    dest=root/'models'/tag
    dest.mkdir(exist_ok=True)
    np.savez_compressed(dest/'panel.npz',classes=classes,regions=selected,reference=ref)
    prediction=dict(truth=parts[-1][0],classes=classes,regions=selected,seed=SEEDS,same_panel_NNLS=np.array(fits))
    curves=[]
    for method in (PROTOCOL['fits'] if native_run else METHODS):
        preds=[]
        for seed in SEEDS:
            p,trajectory=fit(method,seed,ref,states,counts,data,dest/f'{method}_{seed}.pt')
            preds.append(p)
            curves.extend([dict(tissue=tissue,fold=fold,method=method,seed=seed,**row) for row in trajectory])
        prediction[method]=np.asarray(preds)
        print(tag,method,len(preds),'complete',flush=True)
    np.savez_compressed(root/'predictions'/(tag+'.npz'),**prediction)
    write_table(root/'source_data'/(tag+'_curves.tsv'),curves)
    write_json(dest/'fit.json',dict(tissue=tissue,fold=fold,classes=classes,fit_donors=sorted(training),test_donors=sorted(held),
               panel=list(map(int,selected)),case_counts=sizes,molecules_per_case=MOLECULES,epochs=EPOCHS,mixture_seeds=[base,base+1,base+2],
               measured_channels='joint native 5mC and 5hmC' if native_run else 'combined',model_seeds=SEEDS,protocol=sha(HERE/'protocol.json'),implementation=sha(Path(__file__)),
               samples={s['sample']:json.loads((cache/(s['sample']+'.json')).read_text())['sha256'] for s in rows if s['tissue']==tissue}))
    print('Finished',tag,flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('tissue',choices=FOLDS)
    parser.add_argument('fold',type=int,choices=[1,2,3])
    parser.add_argument('--native-run',type=Path,help='Donor-labelled sorted native reads prepared by native_molecules.py')
    args=parser.parse_args()
    run(args.tissue,args.fold,args.native_run)
