# SPDX-License-Identifier: GPL-3.0-only
"""Methylation adaptation of pinned TAPE and neural weighting of a simplex QP.

TAPE upstream: poseidonchan/TAPE@8ffb2f4600e1cbc689c6b1b1f428e1ddac773c6e.
Changes: explicit coverage/missingness, masked beta reconstruction, bounded
methylation signatures and simplex fractions during both training and inference.
No RNA count normalization, patient labels or imputed CpG observations are used.
"""
from __future__ import annotations
import importlib.util
import math
import warnings
from pathlib import Path
import sys
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

VENDOR = Path(__file__).resolve().parents[1] / 'hybrid_20261124/vendor'
sys.path.insert(0, str(VENDOR / 'python'))
from qpth.qp import QPFunction
_spec = importlib.util.spec_from_file_location('pinned_tape_model', VENDOR / 'TAPE/model.py')
_upstream = importlib.util.module_from_spec(_spec)
with warnings.catch_warnings():
    _spec.loader.exec_module(_upstream)
RIDGE = 1e-6


def input_channels(x, n):
    return torch.cat([torch.where(n > 0, x, .5), (n > 0).to(x.dtype),
                      torch.log1p(n.clamp(max=100)) / math.log(101)], 1)


def reconstruction_loss(reconstructed, x, n):
    w = n.clamp(min=0, max=20)
    error = (reconstructed - torch.where(n > 0, x, 0)).abs() * w
    return (error.sum(1) / w.sum(1).clamp_min(1)).mean()


class MethylationTAPE(_upstream.AutoEncoder):
    def __init__(self, reference):
        reference = torch.as_tensor(reference, dtype=torch.float32)
        features, classes = reference.shape
        super().__init__(features * 3, classes)
        self.features = features
        self.decoder[-1] = nn.Linear(512, features, bias=False)
        # Initialize the effective decoder with the admitted reference signatures.
        with torch.no_grad():
            for layer in self.decoder:
                layer.weight.zero_()
                k = min(layer.weight.shape)
                layer.weight[:k, :k] = torch.eye(k)
            self.decoder[-1].weight.zero_()
            self.decoder[-1].weight[:, :classes] = reference
        self.register_buffer('reference_anchor', reference.T.clone())

    def sigmatrix(self):
        return super().sigmatrix().clamp(max=1)

    def forward(self, x, n):
        fractions = torch.softmax(self.encode(input_channels(x, n)), 1)
        signatures = self.sigmatrix()
        return fractions @ signatures, fractions, signatures


def qp_components(A, x, weights, ridge=RIDGE):
    # Double precision is important for very similar reference columns.
    A, x, weights = A.double(), x.double(), weights.double()
    weights = weights / weights.sum(1, keepdim=True).clamp_min(1e-20)
    H = torch.einsum('bf,fk,fl->bkl', weights, A, A)
    H = (H + H.transpose(1, 2)) / 2
    H = H + ridge * torch.eye(A.shape[1], dtype=H.dtype, device=H.device)
    b = (weights * x) @ A
    return H, b


def simplex_qp(A, x, weights, ridge=RIDGE):
    H, b = qp_components(A, x, weights, ridge)
    k = A.shape[1]
    eye = torch.eye(k, dtype=H.dtype, device=H.device)
    pred = QPFunction(eps=1e-10, verbose=-1, maxIter=40, notImprovedLim=5)(
        H, -b, -eye, torch.zeros(k, dtype=H.dtype, device=H.device),
        torch.ones(1, k, dtype=H.dtype, device=H.device),
        torch.ones(1, dtype=H.dtype, device=H.device))
    return pred


def kkt_residual(A, x, weights, prediction):
    H, b = qp_components(A, x, weights)
    p = prediction.double()
    g = torch.bmm(H, p[:, :, None]).squeeze(2) - b
    active = p > 1e-6
    lam = (g * active).sum(1) / active.sum(1).clamp_min(1)
    stationarity = torch.where(active, (g-lam[:, None]).abs(),
                               (lam[:, None]-g).clamp_min(0)).amax(1)
    feasibility = torch.maximum((-p).clamp_min(0).amax(1), (p.sum(1)-1).abs())
    return torch.maximum(stationarity, feasibility)


class NeuralWeightedNNLS(nn.Module):
    def __init__(self, reference, variance, studies):
        super().__init__()
        A = torch.as_tensor(reference, dtype=torch.float32)
        variance = torch.as_tensor(np.nan_to_num(variance, nan=.02), dtype=torch.float32)
        reliability = 1 / (.0025 + variance)
        reliability = reliability / reliability.median()
        static = torch.stack([A.mean(1), A.std(1, unbiased=False),
                              A.amax(1)-A.amin(1), variance.clamp(max=1),
                              torch.as_tensor(studies, dtype=torch.float32).mean(1).log1p()/math.log(10)], 1)
        self.register_buffer('A', A)
        self.register_buffer('static', static)
        self.register_buffer('reliability', reliability)
        self.region_logits = nn.Parameter(torch.zeros(len(A)))
        self.weight_net = nn.Sequential(nn.Linear(7, 24), nn.GELU(),
                                        nn.Linear(24, 16), nn.GELU(), nn.Linear(16, 1))
        nn.init.zeros_(self.weight_net[-1].weight)
        nn.init.zeros_(self.weight_net[-1].bias)

    def weights(self, x, n, learned=True):
        base = n.clamp(min=0, max=20) * self.reliability[None]
        if not learned:
            return base, torch.ones_like(base)
        inputs = torch.cat([torch.where(n>0, x, .5)[:, :, None],
                            (torch.log1p(n.clamp(max=100))/math.log(101))[:, :, None],
                            self.static[None].expand(len(x), -1, -1)], 2)
        logits = self.weight_net(inputs).squeeze(-1) + self.region_logits[None]
        multiplier = torch.exp(math.log(4) * torch.tanh(logits))
        return base * multiplier, multiplier

    def forward(self, x, n, learned=True):
        weights, multiplier = self.weights(x, n, learned)
        return simplex_qp(self.A, torch.where(n>0, x, 0), weights).float(), weights, multiplier


def predict(model, x, n, device, batch_size=64, learned=True):
    model.eval()
    predictions, residuals = [], []
    with torch.no_grad():
        for i in range(0, len(x), batch_size):
            xx = torch.as_tensor(x[i:i+batch_size], device=device, dtype=torch.float32)
            nn_ = torch.as_tensor(n[i:i+batch_size], device=device, dtype=torch.float32)
            if isinstance(model, MethylationTAPE):
                _, pred, _ = model(xx, nn_)
                residuals.extend([0.] * len(pred))
            else:
                pred, weights, _ = model(xx, nn_, learned=learned)
                residuals.extend(kkt_residual(model.A, torch.where(nn_>0,xx,0),weights,pred).cpu().tolist())
            predictions.append(pred.cpu().numpy())
    return np.concatenate(predictions), np.asarray(residuals)


def adapt_tape(model, x, n, device, steps, seed):
    """Unlabeled overall-mode adaptation; callers reset weights for every cohort."""
    x = torch.as_tensor(x, dtype=torch.float32, device=device)
    n = torch.as_tensor(n, dtype=torch.float32, device=device)
    model.eval()
    with torch.no_grad():
        _, prior, signature = model(x, n)
        prior, signature = prior.detach(), signature.detach()
    opt_d = torch.optim.Adam(model.decoder.parameters(), lr=1e-4)
    opt_e = torch.optim.Adam(model.encoder.parameters(), lr=1e-4)
    records = []
    for stage, optimizer in [('decoder', opt_d), ('encoder', opt_e)]:
        for i in range(steps):
            # Retain upstream alternating decoder/encoder adaptation and anchors.
            torch.manual_seed(seed)
            model.train()
            optimizer.zero_grad(set_to_none=True)
            model.zero_grad(set_to_none=True)
            recon, pred, sig = model(x, n)
            reconstruction = reconstruction_loss(recon, x, n)
            anchor = F.l1_loss(sig, signature) if stage == 'decoder' else F.l1_loss(pred, prior)
            loss = reconstruction + anchor
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5)
            optimizer.step()
            records.append(dict(stage=stage,step=i+1,reconstruction=float(reconstruction.detach()),anchor=float(anchor.detach())))
    model.eval()
    with torch.no_grad():
        _, pred, sig = model(x, n)
    return pred.cpu().numpy(), records
