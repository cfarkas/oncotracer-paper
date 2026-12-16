"""Neural strategies for the blood deconvolution benchmark.

1. EncoderDecoder: supervised denoising encoder-decoder (retrained autoencoder).  Inputs are
   measured methylation, observed/missing masks and CpG coverage per marker region, passed through
   learnable hard-concrete region gates (Louizos et al., ICLR 2018).  A hierarchical head predicts
   parent-lineage and within-parent fractions; the decoder reconstructs observed methylation as the
   reference mixture A @ fractions plus a low-rank sample-level deviation.  The gates can also
   select regions for NNLS (the original Codex use of the autoencoder).
2. HybridCorrector: Bayesian-neural hybrid.  A small network takes the read-level Bayesian mixture
   posterior and NNLS estimates (plus coverage summaries) and outputs a residual correction of the
   posterior log-fractions.  It is trained on cross-fitted mixtures whose reference profiles were
   excluded from the reference used to compute its inputs, so it learns realistic reference mismatch.
"""
from __future__ import annotations

import math
import time

import numpy as np
import torch
from torch import nn

from core import FINE_PARENT


def parent_structure(classes):
    parents = sorted(set(FINE_PARENT[c] for c in classes))
    index = torch.tensor([parents.index(FINE_PARENT[c]) for c in classes])
    return parents, index


class HardConcrete(nn.Module):
    """Stochastic L0 gates; open probability is differentiable through log_alpha."""

    def __init__(self, n, init_open=0.8, beta=2 / 3, gamma=-0.1, zeta=1.1):
        super().__init__()
        self.beta, self.gamma, self.zeta = beta, gamma, zeta
        self.shift = beta * math.log(-gamma / zeta)
        self.log_alpha = nn.Parameter(torch.full((n,), math.log(init_open / (1 - init_open)) + self.shift))

    def forward(self, batch):
        if self.training:
            u = torch.rand(batch, self.log_alpha.numel(), device=self.log_alpha.device).clamp(1e-6, 1 - 1e-6)
            s = torch.sigmoid((torch.log(u) - torch.log1p(-u) + self.log_alpha) / self.beta)
        else:
            s = torch.sigmoid(self.log_alpha).expand(batch, -1)
        return (s * (self.zeta - self.gamma) + self.gamma).clamp(0, 1)

    def open_probability(self):
        return torch.sigmoid(self.log_alpha - self.shift)


class EncoderDecoder(nn.Module):
    def __init__(self, regions, classes, hidden=512, latent=64, rank=8, dropout=0.2, gates=True, init_open=0.8):
        super().__init__()
        self.classes = list(classes)
        parents, index = parent_structure(classes)
        self.register_buffer('child_parent', index)
        group = torch.zeros(len(classes), len(parents))
        group[torch.arange(len(classes)), index] = 1
        self.register_buffer('group', group)
        self.gates = HardConcrete(regions, init_open) if gates else None
        self.encoder = nn.Sequential(
            nn.Linear(3 * regions, hidden), nn.LayerNorm(hidden), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(hidden, 256), nn.GELU(), nn.Dropout(dropout), nn.Linear(256, latent), nn.GELU())
        self.parent_head = nn.Linear(latent, len(parents))
        self.child_head = nn.Linear(latent, len(classes))
        self.deviation = nn.Sequential(nn.Linear(latent, rank), nn.Tanh())
        self.basis = nn.Parameter(torch.zeros(rank, regions))

    def forward(self, x, observed, coverage):
        gate = self.gates(len(x)) if self.gates is not None else 1.0
        h = torch.cat([(x - 0.5) * observed * gate, observed * gate, coverage * observed * gate], 1)
        z = self.encoder(h)
        parent = torch.softmax(self.parent_head(z), 1)
        logits = self.child_head(z)
        logits = logits - logits.max(1, keepdim=True).values
        e = torch.exp(logits)
        within = e / (e @ self.group)[:, self.child_parent]
        fine = parent[:, self.child_parent] * within
        return fine, z

    def reconstruct(self, fine, z, A):
        return (fine @ A.T + self.deviation(z) @ self.basis).clamp(1e-3, 1 - 1e-3)


def tensors(batch, device):
    sites = batch['sites'].to(device=device, dtype=torch.float32)
    calls = batch['calls'].to(device=device, dtype=torch.float32)
    meth = batch['meth'].to(device=device, dtype=torch.float32)
    observed = (calls > 0).float()
    x = torch.where(calls > 0, meth / calls.clamp_min(1), torch.zeros_like(calls))
    coverage = torch.log1p(sites.clamp(max=50)) / math.log(51)
    weight = torch.sqrt(sites.clamp(max=20)) * observed
    return x, observed, coverage, weight


def thin(batch, generator, low=0.35):
    """Coverage dropout augmentation: keep each observed region with a per-mixture retention."""
    calls = batch['calls']
    keep = torch.rand(calls.shape, generator=generator, device=calls.device) < (
        low + (1 - low) * torch.rand((calls.shape[0], 1), generator=generator, device=calls.device))
    return {k: (v * keep if k in ('sites', 'calls', 'meth') else v) for k, v in batch.items()}


def train_encoder_decoder(pool, validation, A, classes, device, epochs=60, batch_size=256, lr=1e-3, gate_lr=2e-2,
                          reconstruction=0.5, sparsity=0.2, patience=8, minimum_epochs=10, seed=0, log=print,
                          gates=True, fixed_epochs=None):
    """Train on pool (dict of int16 arrays: sites, calls, meth, y); early-stop on validation TV."""
    torch.manual_seed(seed)
    generator = torch.Generator(device=device).manual_seed(seed)
    P = pool['sites'].shape[1]
    model = EncoderDecoder(P, classes, gates=gates).to(device)
    A_t = torch.as_tensor(np.nan_to_num(A, nan=0.5), dtype=torch.float32, device=device)
    gate_params = [model.gates.log_alpha] if gates else []
    other = [p for n, p in model.named_parameters() if n != 'gates.log_alpha']
    optimizer = torch.optim.AdamW([dict(params=other, lr=lr, weight_decay=1e-4),
                                   dict(params=gate_params, lr=gate_lr, weight_decay=0.0)])
    data = {k: torch.as_tensor(pool[k], device=device) for k in ('sites', 'calls', 'meth')}
    data['y'] = torch.as_tensor(pool['y'], dtype=torch.float32, device=device)
    N = len(data['y'])
    history, best, best_state, stale = [], float('inf'), None, 0
    total_epochs = fixed_epochs or epochs
    start = time.monotonic()
    for epoch in range(1, total_epochs + 1):
        model.train()
        order = torch.randperm(N, generator=generator, device=device)
        sums = dict(loss=0.0, ce=0.0, rec=0.0, n=0)
        for b in range(0, N, batch_size):
            idx = order[b:b + batch_size]
            batch = thin({k: v[idx] for k, v in data.items()}, generator)
            x, observed, coverage, weight = tensors(batch, device)
            fine, z = model(x, observed, coverage)
            y = batch['y']
            ce = -(y * torch.log(fine.clamp_min(1e-8))).sum(1).mean()
            recon = model.reconstruct(fine, z, A_t)
            rec = ((weight * (x - recon) ** 2).sum(1) / weight.sum(1).clamp_min(1)).mean()
            l0 = model.gates.open_probability().mean() if gates else torch.zeros((), device=device)
            loss = ce + reconstruction * rec + sparsity * l0
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            sums['loss'] += float(loss) * len(idx)
            sums['ce'] += float(ce) * len(idx)
            sums['rec'] += float(rec) * len(idx)
            sums['n'] += len(idx)
        row = dict(epoch=epoch, train_loss=sums['loss'] / sums['n'], train_cross_entropy=sums['ce'] / sums['n'],
                   train_reconstruction=sums['rec'] / sums['n'],
                   open_gate_fraction=float((model.gates.open_probability() > 0.5).float().mean()) if gates else 1.0,
                   mean_open_probability=float(model.gates.open_probability().mean()) if gates else 1.0,
                   seconds=time.monotonic() - start)
        if validation is not None and fixed_epochs is None:
            pred = predict_encoder_decoder(model, validation, device)
            tv = float(np.mean(np.abs(pred - validation['y']).sum(1) / 2))
            row['validation_mean_TV'] = tv
            if tv < best - 1e-4:
                best, stale = tv, 0
                best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
                row['best'] = True
            else:
                stale += 1
        history.append(row)
        log(f"[encoder-decoder] epoch {epoch}/{total_epochs} loss {row['train_loss']:.4f} CE {row['train_cross_entropy']:.4f} "
            f"rec {row['train_reconstruction']:.4f} gates open {row['open_gate_fraction']:.3f} (mean p {row['mean_open_probability']:.3f})"
            + (f" | inner validation TV {100 * row['validation_mean_TV']:.2f} pp" if 'validation_mean_TV' in row else '')
            + f" | {row['seconds']:.0f}s")
        if validation is not None and fixed_epochs is None and epoch >= minimum_epochs and stale >= patience:
            break
    if best_state is not None:
        model.load_state_dict(best_state)
    best_epoch = int(np.argmin([r.get('validation_mean_TV', np.inf) for r in history]) + 1) if validation is not None and fixed_epochs is None else total_epochs
    return model, history, best_epoch


@torch.no_grad()
def predict_encoder_decoder(model, data, device, batch_size=512):
    model.eval()
    out = []
    for b in range(0, len(data['sites']), batch_size):
        batch = {k: torch.as_tensor(data[k][b:b + batch_size]) for k in ('sites', 'calls', 'meth')}
        x, observed, coverage, _ = tensors(batch, device)
        fine, _ = model(x, observed, coverage)
        out.append(fine.cpu().numpy())
    return np.concatenate(out).astype(np.float64)


class HybridCorrector(nn.Module):
    """Residual correction of Bayesian log-fractions from low-dimensional summaries."""

    def __init__(self, K, extra, hidden=128, dropout=0.1):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(3 * K + extra, hidden), nn.GELU(), nn.Dropout(dropout),
                                 nn.Linear(hidden, hidden), nn.GELU(), nn.Linear(hidden, K))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, brm, nnls_fraction, sd, extra):
        base = torch.log(brm.clamp_min(1e-4))
        h = torch.cat([base, torch.log(nnls_fraction.clamp_min(1e-4)), sd, extra], 1)
        return torch.softmax(base + self.net(h), 1)


def hybrid_features(brm, nnls_fraction, concentration, regions, rho):
    total = concentration.sum(1, keepdims=True)
    mean = concentration / total
    sd = np.sqrt(mean * (1 - mean) / (total + 1))
    extra = np.stack([np.log1p(regions) / 10, rho], 1)
    nn_ = np.where(np.isfinite(nnls_fraction), nnls_fraction, brm)
    return [torch.as_tensor(a, dtype=torch.float32) for a in (brm, nn_, sd * 10, extra)]


def train_hybrid(train, validation, K, epochs=300, lr=2e-3, seed=0, patience=25, log=print, fixed_epochs=None):
    torch.manual_seed(seed)
    model = HybridCorrector(K, 2)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-3)
    xs = hybrid_features(*train['features'])
    y = torch.as_tensor(train['y'], dtype=torch.float32)
    if validation is not None:
        vx = hybrid_features(*validation['features'])
        vy = validation['y']
    best, state, stale, history = float('inf'), None, 0, []
    for epoch in range(1, (fixed_epochs or epochs) + 1):
        model.train()
        order = torch.randperm(len(y))
        for b in range(0, len(y), 256):
            idx = order[b:b + 256]
            pred = model(*[a[idx] for a in xs])
            loss = -(y[idx] * torch.log(pred.clamp_min(1e-8))).sum(1).mean()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        row = dict(epoch=epoch, train_cross_entropy=float(loss))
        if validation is not None and fixed_epochs is None:
            model.eval()
            with torch.no_grad():
                pv = model(*vx).numpy()
            tv = float(np.mean(np.abs(pv - vy).sum(1) / 2))
            row['validation_mean_TV'] = tv
            if tv < best - 1e-5:
                best, stale, state = tv, 0, {k: v.clone() for k, v in model.state_dict().items()}
            else:
                stale += 1
            if stale >= patience:
                history.append(row)
                break
        history.append(row)
    if state is not None:
        model.load_state_dict(state)
    best_epoch = int(np.argmin([r.get('validation_mean_TV', np.inf) for r in history]) + 1) if validation is not None and fixed_epochs is None else len(history)
    log(f'[hybrid] stopped after {len(history)} epochs; best epoch {best_epoch}' + (f'; inner validation TV {100 * best:.2f} pp' if validation is not None and fixed_epochs is None else ''))
    return model, history, best_epoch


@torch.no_grad()
def predict_hybrid(model, features):
    model.eval()
    return model(*hybrid_features(*features)).numpy().astype(np.float64)
