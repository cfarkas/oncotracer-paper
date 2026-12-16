"""Reference-guided cross-attention for regional blood methylation counts.

Columns follow the fitting panel's region and cell-type order. Each cell type
queries the available regional measurements. The fractions reconstruct the
observed methylation using the same fitting atlas. All model inputs are
regional measurements shared by the full Figure 4 blood panel.
"""
import torch
from torch import nn
from torch.nn import functional as F


class BloodRegionTransformer(nn.Module):
    def __init__(self, reference, supported, width=32, heads=4):
        super().__init__()
        atlas = torch.as_tensor(reference, dtype=torch.float32).detach().clone()
        support = torch.as_tensor(supported, dtype=torch.bool).detach().clone()
        if atlas.ndim != 2 or support.shape != (atlas.shape[1],) or not support.any():
            raise ValueError("Expected a region-by-cell-type atlas and a nonempty cell-type support mask")
        available = torch.isfinite(atlas[:, support]).all(dim=1)
        measured = atlas[:, support][torch.isfinite(atlas[:, support])]
        if not available.any() or (measured < 0).any() or (measured > 1).any():
            raise ValueError("Expected reference fractions in [0, 1] and at least one complete region")
        if heads < 1 or width < 1 or width % heads:
            raise ValueError("The embedding width must be a positive multiple of the head count")
        # A neutral entry never contributes to reconstruction of a usable region.
        atlas = torch.where(available[:, None] & support[None, :], atlas, 0.5)
        self.register_buffer("atlas", atlas)
        self.register_buffer("support", support)
        self.register_buffer("available", available)
        states = atlas.shape[1]
        self.regions = nn.Sequential(nn.Linear(states + 3, width), nn.GELU(), nn.LayerNorm(width))
        self.queries = nn.Parameter(torch.empty(states, width))
        nn.init.normal_(self.queries, std=width**-0.5)
        self.attention = nn.MultiheadAttention(width, heads, batch_first=True)
        self.norm = nn.LayerNorm(width)
        self.readout = nn.Sequential(nn.Linear(width, width), nn.GELU(), nn.Linear(width, 1))

    def _observed(self, meth, calls, sites, region_index=None):
        if (calls.ndim != 2 or meth.shape != calls.shape or sites.shape != calls.shape
                or (region_index is None and calls.shape[1] != len(self.atlas))
                or (region_index is not None and region_index.shape != calls.shape)):
            raise ValueError("Counts must have shape (mixtures, fitting-panel regions)")
        available = self.available if region_index is None else self.available[region_index]
        return (available & torch.isfinite(sites) & (sites > 0) & torch.isfinite(calls)
                & (calls > 0) & torch.isfinite(meth) & (meth >= 0) & (meth <= calls))

    def forward(self, meth, calls, sites, visible=None, region_index=None):
        """Return fractions in atlas order. Insufficient coverage yields a row of NaNs."""
        observed = self._observed(meth, calls, sites, region_index)
        if visible is not None:
            if visible.dtype != torch.bool or visible.shape != observed.shape:
                raise ValueError("The visibility mask must be boolean and match the observations")
            observed = observed & visible
        # Same minimum evidence as core.enough() in the Figure 4 blood benchmark.
        usable = (observed.sum(1) >= 50) & (torch.where(observed, sites, 0).sum(1) >= 100)
        result = self.atlas.new_full((len(calls), len(self.support)), float("nan"))
        if not usable.any():
            return result
        keep = observed[usable].any(0)
        obs = observed[usable][:, keep]
        atlas = self.atlas[keep] if region_index is None else self.atlas[region_index[usable][:, keep]]
        counts, modified, n_sites = [torch.where(obs, values[usable][:, keep], 0).to(atlas.dtype)
                                     for values in (calls, meth, sites)]
        measures = torch.stack((modified / counts.clamp_min(1) - .5, torch.log1p(counts),
                                torch.log1p(n_sites)), dim=-1)
        signatures = (atlas - .5).expand(len(counts), -1, -1)
        tokens = self.regions(torch.cat((measures, signatures), dim=-1))
        queries = self.queries.expand(len(counts), -1, -1)
        context, _ = self.attention(queries, tokens, tokens, key_padding_mask=~obs, need_weights=False)
        logits = self.readout(self.norm(queries + context)).squeeze(-1)
        fractions = torch.softmax(logits.masked_fill(~self.support, -torch.inf), dim=1)
        return result.index_copy(0, torch.where(usable)[0], fractions)

    def training_loss(self, fractions, truth, meth, calls, sites, hidden, detection_weight=.25,
                      reconstruction_weight=.2, region_index=None):
        """Fit known fractions and reconstruct measured regions withheld in forward(..., visible=~hidden)."""
        if hidden.dtype != torch.bool or hidden.shape != calls.shape:
            raise ValueError("The held-back region mask must be boolean and match the observations")
        if fractions.shape != truth.shape or fractions.shape != (len(calls), len(self.support)):
            raise ValueError("Expected matching mixture fractions and truth in fitting-panel class order")
        valid = torch.isfinite(fractions).all(1) & torch.isfinite(truth).all(1)
        valid &= truth[:, ~self.support].sum(1) < 1e-6
        if not valid.any():
            raise ValueError("No assessable training mixtures with supported labels")
        pred = fractions[valid]
        target = truth[valid].to(pred.dtype)
        if (target < 0).any() or not torch.allclose(target.sum(1), torch.ones_like(target[:, 0]), atol=2e-5):
            raise ValueError("Known mixture fractions must be nonnegative and sum to one")
        loss = (pred - target).abs().sum(1).mean() / 2
        if detection_weight:
            present = target >= .05
            tested = self.support & present.any(0)
            if tested.any():
                soft = torch.sigmoid((pred[:, tested] - .05) / .015)
                pos = present[:, tested]
                f1 = 2 * (soft * pos).sum(0) / (soft.sum(0) + pos.sum(0)).clamp_min(1e-8)
                loss = loss + detection_weight * (1 - f1.mean())
        if reconstruction_weight:
            held = (self._observed(meth, calls, sites, region_index) & hidden)[valid]
            measured_rows = held.any(1)
            if measured_rows.any():
                depth = torch.where(held, calls[valid], 0).to(pred.dtype)
                modified = torch.where(held, meth[valid], 0).to(pred.dtype)
                observed_rate = modified / depth.clamp_min(1)
                if region_index is None:
                    expected_rate = pred @ self.atlas.T
                else:
                    expected_rate = torch.bmm(self.atlas[region_index[valid]], pred.unsqueeze(2)).squeeze(2)
                expected_rate = expected_rate.clamp(1e-5, 1-1e-5)
                error = F.binary_cross_entropy(expected_rate, observed_rate, reduction="none")
                # Limit the influence of deeply sequenced regions on the reconstruction term.
                weight = depth.clamp_max(20)
                per_sample = (error * weight).sum(1) / weight.sum(1).clamp_min(1)
                loss = loss + reconstruction_weight * per_sample[measured_rows].mean()
        return loss
