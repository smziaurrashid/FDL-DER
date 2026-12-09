"""Mandatory SplitNN (AvgPool) - jointly trained vertical-FL baseline.

Three independent local MLPs (one per client, each consuming only its own 8-d
feature vector) -> 6 cut-layer activations each -> neuron-wise MEAN across the
three aligned client vectors -> global MLP -> 7 logits. Joint gradient
propagation from the global loss to every local encoder. Per-client feature
transforms fit on TRAIN only. Early stopping on validation loss, best checkpoint
restored. Single-process logical simulation (no real distributed transport, no
formal privacy guarantee) - disclosed as such.
"""
from __future__ import annotations
import copy
import numpy as np
import torch
import torch.nn as nn

N_CLASSES = 7


class LocalEncoder(nn.Module):
    def __init__(self, in_dim, hidden, cut):
        super().__init__()
        layers, d = [], in_dim
        for h in hidden:
            layers += [nn.Linear(d, h), nn.ReLU()]
            d = h
        layers += [nn.Linear(d, cut), nn.ReLU()]
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


class GlobalHead(nn.Module):
    def __init__(self, cut, hidden, n_cls):
        super().__init__()
        layers, d = [], cut
        for h in hidden:
            layers += [nn.Linear(d, h), nn.ReLU()]
            d = h
        layers += [nn.Linear(d, n_cls)]
        self.net = nn.Sequential(*layers)

    def forward(self, z):
        return self.net(z)


class SplitNN:
    def __init__(self, areas, cfg, seed=42):
        self.areas = list(areas)
        self.cfg = cfg["models"]["splitnn"]
        self.seed = seed
        torch.manual_seed(seed)
        self.mean_, self.std_ = {}, {}
        self.encoders, self.head = None, None
        self.history = {"train_loss": [], "val_loss": []}
        self.best_epoch = None
        self.best_val_loss = None

    def _scale(self, Xd, fit=False):
        out = {}
        for a in self.areas:
            x = np.asarray(Xd[a], dtype=np.float32)
            if fit:
                self.mean_[a] = x.mean(0); self.std_[a] = x.std(0) + 1e-6
            out[a] = (x - self.mean_[a]) / self.std_[a]
        return out

    def _tensors(self, Xd):
        return {a: torch.tensor(Xd[a], dtype=torch.float32) for a in self.areas}

    def _forward(self, Xt):
        cuts = [self.encoders[a](Xt[a]) for a in self.areas]
        pooled = torch.mean(torch.stack(cuts, 0), dim=0)   # neuron-wise AvgPool
        return self.head(pooled)

    def fit(self, Xtr, ytr, Xval, yval, class_weight=None):
        c = self.cfg
        Xtr = self._scale(Xtr, fit=True); Xval = self._scale(Xval)
        Xtr_t, Xval_t = self._tensors(Xtr), self._tensors(Xval)
        ytr_t = torch.tensor(ytr, dtype=torch.long)
        yval_t = torch.tensor(yval, dtype=torch.long)
        in_dim = Xtr[self.areas[0]].shape[1]
        self.encoders = nn.ModuleDict(
            {a: LocalEncoder(in_dim, c["local_hidden"], c["cut_dim"]) for a in self.areas})
        self.head = GlobalHead(c["cut_dim"], c["global_hidden"], N_CLASSES)
        params = list(self.head.parameters())
        for a in self.areas:
            params += list(self.encoders[a].parameters())
        opt = torch.optim.Adam(params, lr=c["lr"])
        w = None if class_weight is None else torch.tensor(class_weight, dtype=torch.float32)
        lossf = nn.CrossEntropyLoss(weight=w)

        n = len(ytr); bs = c["batch_size"]
        best_val, best_state, patience = np.inf, None, 0
        rng = np.random.default_rng(self.seed)
        grad_ok = {a: False for a in self.areas}
        for epoch in range(c["max_epochs"]):
            perm = rng.permutation(n)
            self.head.train(); [self.encoders[a].train() for a in self.areas]
            tot = 0.0
            for i in range(0, n, bs):
                idx = perm[i:i + bs]
                xb = {a: Xtr_t[a][idx] for a in self.areas}
                yb = ytr_t[idx]
                opt.zero_grad()
                logits = self._forward(xb)
                loss = lossf(logits, yb)
                loss.backward()
                if epoch == 0 and i == 0:
                    for a in self.areas:
                        g = self.encoders[a].net[0].weight.grad
                        grad_ok[a] = bool(g is not None and g.abs().sum().item() > 0)
                opt.step()
                tot += loss.item() * len(idx)
            with torch.no_grad():
                self.head.eval(); [self.encoders[a].eval() for a in self.areas]
                vl = lossf(self._forward(Xval_t), yval_t).item()
            self.history["train_loss"].append(tot / n)
            self.history["val_loss"].append(vl)
            if vl < best_val - 1e-5:
                best_val, patience = vl, 0
                # v4.2 fix: deepcopy to prevent state_dict aliasing (tensors are views)
                best_state = {"head": copy.deepcopy(self.head.state_dict()),
                              "enc": {a: copy.deepcopy(self.encoders[a].state_dict())
                                      for a in self.areas}}
                self.best_epoch = epoch
                self.best_val_loss = float(vl)
            else:
                patience += 1
                if patience >= c["patience"]:
                    break
        if best_state:
            self.head.load_state_dict(best_state["head"])
            for a in self.areas:
                self.encoders[a].load_state_dict(best_state["enc"][a])
        self.grad_ok = grad_ok
        return self

    def predict_proba(self, Xd):
        Xs = self._scale(Xd)
        Xt = self._tensors(Xs)
        with torch.no_grad():
            self.head.eval(); [self.encoders[a].eval() for a in self.areas]
            logits = self._forward(Xt)
            return torch.softmax(logits, dim=1).numpy()

    def state_dicts(self):
        return {"head": self.head.state_dict(),
                "encoders": {a: self.encoders[a].state_dict() for a in self.areas},
                "scaler_mean": self.mean_, "scaler_std": self.std_,
                "best_epoch": self.best_epoch}
