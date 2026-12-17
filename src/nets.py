"""PyTorch architectures and a generic trainer (GPU when available).

* MLPNet      - baseline multilayer perceptron on the tabular feature vector.
* CNN1DNet    - baseline 1-D convolutional network on the vertical profile + scalar covariates.
* DAPTNet     - Depth-Attention Profile Transformer, the neural branch of the proposed PhyStack-RK.
"""
from __future__ import annotations

import copy
import math

import numpy as np

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
except ImportError:  # pragma: no cover
    torch = None
    nn = None


# --------------------------------------------------------------------------- architectures
if torch is not None:

    class MLPNet(nn.Module):
        def __init__(self, n_tab, hidden=128, n_layers=3, dropout=0.1, hetero=False, **_):
            super().__init__()
            layers, d = [], n_tab
            for _ in range(n_layers):
                layers += [nn.Linear(d, hidden), nn.GELU(), nn.Dropout(dropout)]
                d = hidden
            self.body = nn.Sequential(*layers)
            self.head = nn.Linear(d, 2 if hetero else 1)

        def forward(self, seq, tab):
            return self.head(self.body(tab))

    class CNN1DNet(nn.Module):
        def __init__(self, n_tab, n_ch=2, channels=32, kernel=5, dropout=0.1, hidden=64, hetero=False, **_):
            super().__init__()
            pad = kernel // 2
            self.conv = nn.Sequential(
                nn.Conv1d(n_ch, channels, kernel, padding=pad), nn.BatchNorm1d(channels), nn.GELU(),
                nn.Conv1d(channels, 2 * channels, kernel, padding=pad), nn.BatchNorm1d(2 * channels), nn.GELU(),
                nn.Conv1d(2 * channels, 2 * channels, kernel, padding=pad), nn.BatchNorm1d(2 * channels), nn.GELU(),
            )
            self.tab = nn.Sequential(nn.Linear(n_tab, hidden), nn.GELU()) if n_tab > 0 else None
            d = 4 * channels + (hidden if n_tab > 0 else 0)
            self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(d, hidden), nn.GELU(), nn.Dropout(dropout),
                                      nn.Linear(hidden, 2 if hetero else 1))

        def forward(self, seq, tab):
            h = self.conv(seq)
            z = [h.mean(-1), h.amax(-1)]
            if self.tab is not None:
                z.append(self.tab(tab))
            return self.head(torch.cat(z, 1))

    class FourierFeatures(nn.Module):
        """Fixed multi-scale sinusoidal encoding of (lat, lon, time) scaled to [0, 1]."""

        def __init__(self, n_in=3, freqs=(1, 2, 4, 8)):
            super().__init__()
            self.register_buffer("f", torch.tensor(freqs, dtype=torch.float32) * 2 * math.pi)
            self.out_dim = n_in * len(freqs) * 2

        def forward(self, x):
            z = x.unsqueeze(-1) * self.f
            return torch.cat([torch.sin(z), torch.cos(z)], -1).flatten(1)

    class DAPTNet(nn.Module):
        """Depth-Attention Profile Transformer.

        Each pressure level is a token (temperature, vertical gradient) with a learned depth
        embedding; a Transformer encoder models non-local vertical interactions (mixed layer,
        thermocline, inversions); attention pooling yields interpretable depth weights; scalar
        physics descriptors and Fourier space-time features are fused before a heteroscedastic
        Gaussian head (mean, log-variance).
        """

        def __init__(self, n_tab, n_levels=39, n_ch=2, d_model=48, n_heads=4, n_layers=2, dropout=0.1,
                     hidden=96, n_st=3, hetero=True, **_):
            super().__init__()
            self.n_st = n_st
            self.tok = nn.Linear(n_ch, d_model)
            self.depth_emb = nn.Parameter(torch.randn(1, n_levels, d_model) * 0.02)
            enc_layer = nn.TransformerEncoderLayer(d_model, n_heads, 2 * d_model, dropout, batch_first=True,
                                                   norm_first=True, activation="gelu")
            self.encoder = nn.TransformerEncoder(enc_layer, n_layers)
            self.att = nn.Sequential(nn.Linear(d_model, d_model), nn.Tanh(), nn.Linear(d_model, 1))
            self.ff = FourierFeatures(n_st)
            self.tab = nn.Sequential(nn.Linear(n_tab + n_st + self.ff.out_dim, hidden), nn.GELU(), nn.Dropout(dropout))
            self.head = nn.Sequential(nn.Linear(2 * d_model + hidden, hidden), nn.GELU(), nn.Dropout(dropout),
                                      nn.Linear(hidden, 2 if hetero else 1))
            self.last_attn = None

        def forward(self, seq, tab):
            h = self.encoder(self.tok(seq.transpose(1, 2)) + self.depth_emb)
            w = torch.softmax(self.att(h).squeeze(-1), dim=1)
            self.last_attn = w.detach()
            pooled = torch.cat([(w.unsqueeze(-1) * h).sum(1), h.mean(1)], 1)
            st = tab[:, -self.n_st:]  # last columns are space-time scaled to [0, 1]
            t = self.tab(torch.cat([tab, self.ff(st)], 1))
            return self.head(torch.cat([pooled, t], 1))

    ARCHS = {"mlp": MLPNet, "cnn1d": CNN1DNet, "dapt": DAPTNet}


# --------------------------------------------------------------------------- trainer
class TorchRegressor:
    """Trainer with standardisation, grouped early stopping and optional beta-NLL loss."""

    def __init__(self, arch, params=None, seed=0, device="cpu", max_epochs=400, patience=50, batch_size=64,
                 lr=2e-3, weight_decay=1e-4, hetero=False, beta_nll=0.5, val_frac=0.15, use_seq=True):
        self.arch, self.params = arch, dict(params or {})
        self.seed, self.device = seed, device
        self.max_epochs, self.patience, self.batch_size = max_epochs, patience, batch_size
        self.lr, self.weight_decay = self.params.pop("lr", lr), self.params.pop("weight_decay", weight_decay)
        self.hetero, self.beta_nll, self.val_frac, self.use_seq = hetero, beta_nll, val_frac, use_seq
        self.history = {"train": [], "val": []}
        self.last_sigma = None

    # --- preprocessing fitted on the training indices only
    def _prep_fit(self, D, idx):
        tab = D.tab_for(self.arch)[idx]
        self.tab_mu, self.tab_sd = tab.mean(0), tab.std(0) + 1e-8
        seq = D.seq[idx]
        self.seq_mu = seq.mean(axis=(0, 2), keepdims=True)[0]
        self.seq_sd = seq.std(axis=(0, 2), keepdims=True)[0] + 1e-8
        st = D.st01[idx]
        self.st_min, self.st_max = st.min(0), st.max(0)

    def _tensors(self, D, idx):
        tab = (D.tab_for(self.arch)[idx] - self.tab_mu) / self.tab_sd
        if self.arch == "dapt":  # append space-time scaled to [0, 1] for the Fourier encoder
            st = (D.st01[idx] - self.st_min) / (self.st_max - self.st_min + 1e-8)
            tab = np.concatenate([tab, st], 1)
        seq = (D.seq[idx] - self.seq_mu) / self.seq_sd
        f = lambda a: torch.tensor(a, dtype=torch.float32, device=self.device)
        return f(seq), f(tab)

    def _loss(self, out, y):
        if not self.hetero:
            return F.mse_loss(out[:, 0], y)
        mu, logvar = out[:, 0], out[:, 1].clamp(-10, 5)
        var = logvar.exp()
        nll = 0.5 * (logvar + (y - mu) ** 2 / var)
        if self.beta_nll > 0:
            nll = nll * var.detach() ** self.beta_nll
        return nll.mean()

    def fit(self, D, idx, y):
        torch.manual_seed(self.seed)
        rng = np.random.RandomState(self.seed)
        idx = np.asarray(idx)
        self._prep_fit(D, idx)
        self.y_mu, self.y_sd = float(np.mean(y)), float(np.std(y) + 1e-8)
        ys = (np.asarray(y) - self.y_mu) / self.y_sd
        # grouped validation split for early stopping (no group leakage)
        g = D.groups[idx]
        ug = np.unique(g)
        n_val = max(1, int(round(self.val_frac * len(ug))))
        val_groups = set(rng.choice(ug, n_val, replace=False))
        vmask = np.array([gi in val_groups for gi in g])
        if vmask.all() or (~vmask).sum() < 10:
            vmask = rng.rand(len(idx)) < self.val_frac
        tr, va = np.where(~vmask)[0], np.where(vmask)[0]
        seq, tab = self._tensors(D, idx)
        yt = torch.tensor(ys, dtype=torch.float32, device=self.device)
        n_tab = tab.shape[1] - (3 if self.arch == "dapt" else 0)
        net_cls = ARCHS[self.arch]
        self.net = net_cls(n_tab=n_tab, n_ch=seq.shape[1], n_levels=seq.shape[2], hetero=self.hetero,
                           **self.params).to(self.device)
        opt = torch.optim.AdamW(self.net.parameters(), lr=self.lr, weight_decay=self.weight_decay)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=self.max_epochs, eta_min=self.lr * 0.02)
        best, best_state, bad = np.inf, None, 0
        trt = torch.tensor(tr, device=self.device)
        for ep in range(self.max_epochs):
            self.net.train()
            perm = trt[torch.randperm(len(tr), device=self.device)]
            tot = 0.0
            for b in range(0, len(perm), self.batch_size):
                bi = perm[b:b + self.batch_size]
                if len(bi) < 2:
                    continue
                opt.zero_grad()
                loss = self._loss(self.net(seq[bi], tab[bi]), yt[bi])
                loss.backward()
                nn.utils.clip_grad_norm_(self.net.parameters(), 5.0)
                opt.step()
                tot += loss.item() * len(bi)
            sched.step()
            self.net.eval()
            with torch.no_grad():
                out = self.net(seq[va], tab[va])
                vmse = F.mse_loss(out[:, 0], yt[va]).item()
            self.history["train"].append(tot / len(tr))
            self.history["val"].append(vmse)
            if vmse < best - 1e-6:
                best, best_state, bad = vmse, copy.deepcopy(self.net.state_dict()), 0
            else:
                bad += 1
                if bad >= self.patience:
                    break
        if best_state is not None:
            self.net.load_state_dict(best_state)
        self.best_epoch = int(np.argmin(self.history["val"])) + 1
        return self

    def predict(self, D, idx):
        self.net.eval()
        seq, tab = self._tensors(D, np.asarray(idx))
        with torch.no_grad():
            out = self.net(seq, tab).cpu().numpy()
        mu = out[:, 0] * self.y_sd + self.y_mu
        if self.hetero:
            self.last_sigma = np.exp(0.5 * np.clip(out[:, 1], -10, 5)) * self.y_sd
        if hasattr(self.net, "last_attn") and self.net.last_attn is not None:
            self.last_attn = self.net.last_attn.cpu().numpy()
        return mu
