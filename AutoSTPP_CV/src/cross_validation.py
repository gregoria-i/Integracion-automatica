"""
cross_validation.py

The functions in this script came from a private Chartier repositoryFrom this script. 
I am interested in thinning_split, thinning_cv and how to determine the best model
"""
import copy

import numpy as np
import torch
from torch import nn

from autouq.autoint import Cuboid, ProdNet, SumNet, act_dict
from autouq.domain import Domain, mexico_domain  # noqa: F401  (re-exported)

TIME_MODES = ("continuous", "piecewise")
DTYPE = torch.float64
# Removed options still present in saved configs (selected.json, cv_results.json) and buffers
# in old checkpoints; dropped on load (see model_kwargs and _load_from_state_dict).
LEGACY_KWARGS = ("coords", "uv_transform", "quad_h", "quad_order")
LEGACY_BUFFERS = ("uv_A", "uv_b", "gl_nodes", "gl_weights")


def model_kwargs(config):
    """BackgroundPoisson kwargs from a saved config dict, without the removed options."""
    if config.get("coords", "lonlat") != "lonlat":
        raise ValueError(f"coords={config['coords']!r} was removed (use autouq.data.trench_box)")
    return {k: v for k, v in config.items() if k not in LEGACY_KWARGS}


# --------------------------------------------------------------------------- model
class BackgroundPoisson(nn.Module):
    """λ(x, y, t) = exp(log_scale) · Cuboid(net coordinates), in normalised lon/lat/time units.

    The Cuboid has AutoSTPP's structure (sums of ``n_prodnet`` ProdNets for its L and M
    parts); ``log_scale`` only helps optimisation by setting the overall rate directly.
    ``n_periods`` (equal periods of [0, 1]) is used by ``time_mode="piecewise"``.
    ``init_spread`` (k > 0): first-layer initialisation of every 1-D component network with
    slopes w ~ k·U(0.5, 1.5) and transition points −b/w ~ U(0, 1), 
    """

    def __init__(self, n_prodnet=2, hidden_size=16, num_layers=2, activation="tanh",
                 time_mode="continuous", n_periods=4, init_spread=0.0):
        super().__init__()
        if time_mode not in TIME_MODES:
            raise ValueError(f"time_mode must be in {TIME_MODES}")
        self.config = dict(n_prodnet=n_prodnet, hidden_size=hidden_size, num_layers=num_layers,
                           activation=activation, time_mode=time_mode, n_periods=n_periods,
                           init_spread=init_spread)
        self.time_mode = time_mode
        act = act_dict[activation]
        nets = lambda neg: [ProdNet(out_dim=1, neg=neg, activation=act, num_layers=num_layers,
                                    hidden_size=hidden_size) for _ in range(n_prodnet)]
        self.F = Cuboid(L=SumNet(*nets(True)), M=SumNet(*nets(False)))
        self.log_scale = nn.Parameter(torch.zeros(()))
        self.register_buffer("period_edges", torch.linspace(0, 1, n_periods + 1))
        self.register_buffer("tau", (torch.arange(n_periods) + 0.5) / n_periods)
        if init_spread:
            self._spread_init(init_spread)
        self.to(DTYPE)
        self.project()

    @torch.no_grad()
    def _spread_init(self, k):
        """See the class docstring (``init_spread``); uses torch's global RNG."""
        for m in self.F.modules():
            if isinstance(m, ProdNet):
                for seq in (m.x_seq, m.y_seq, m.t_seq):
                    lin = seq[0]
                    w = k * (0.5 + torch.rand_like(lin.weight))
                    lin.weight.copy_(w)
                    lin.bias.copy_(-w[:, 0] * torch.rand_like(lin.bias))

    def project(self):
        """Clamp weights so that the intensity is non-negative (AutoSTPP's ProdNet constraint)."""
        self.F.project()

    def _load_from_state_dict(self, state_dict, prefix, *args, **kwargs):
        for k in LEGACY_BUFFERS:                       # checkpoints saved before the removal
            state_dict.pop(prefix + k, None)
        super()._load_from_state_dict(state_dict, prefix, *args, **kwargs)

    # -- coordinates seen by the network
    def _period(self, t):
        return torch.clamp(torch.bucketize(t, self.period_edges[1:-1], right=True), 0, len(self.tau) - 1)

    def _net_input(self, xyt):
        xyt = torch.as_tensor(xyt, dtype=DTYPE)
        t = self.tau[self._period(xyt[:, 2])] if self.time_mode == "piecewise" else xyt[:, 2]
        return torch.cat([xyt[:, :2], t[:, None]], 1)

    def intensity(self, xyt):
        """λ at points ``xyt`` [N, 3] (normalised lon/lat/time)."""
        return torch.exp(self.log_scale) * self.F(self._net_input(xyt))[:, 0]

    # -- integrals
    def box_integrals(self, xa, xb, ya, yb, ta, tb):
        """∫λ over a batch of lon/lat/time boxes (1-D tensors of bounds, normalised units)."""
        b = [torch.as_tensor(v, dtype=DTYPE).reshape(-1) for v in (xa, xb, ya, yb, ta, tb)]
        xa, xb, ya, yb, ta, tb = torch.broadcast_tensors(*b)
        scale = torch.exp(self.log_scale)
        if self.time_mode == "continuous":
            return scale * self.F.int_lamb(xa, xb, ya, yb, ta, tb)[:, 0]
        out = 0.0                                      # piecewise: exact spatial integral per period
        for p in range(len(self.tau)):
            lo = torch.maximum(ta, self.period_edges[p]); hi = torch.minimum(tb, self.period_edges[p + 1])
            w = torch.clamp(hi - lo, min=0.0)
            out = out + w * self.F.lamb_t(xa, xb, ya, yb, self.tau[p].expand_as(xa))[:, 0]
        return scale * out

    def integral(self, norm_boxes, ta=0.0, tb=1.0):
        """∫λ over the union of ``norm_boxes`` × [ta, tb] (expected number of events)."""
        xa, xb, ya, yb = (torch.tensor([b[i] for b in norm_boxes], dtype=DTYPE) for i in range(4))
        return self.box_integrals(xa, xb, ya, yb, ta, tb).sum()

    def log_likelihood(self, xyt, norm_boxes, integral_weight=1.0):
        """Σ log λ(events) − w ∫λ. ``integral_weight`` rescales the compensator (thinning)."""
        lam = self.intensity(xyt)
        return torch.log(lam.clamp_min(1e-300)).sum() - integral_weight * self.integral(norm_boxes)

    @torch.no_grad()
    def init_scale(self, n_events, norm_boxes):
        """Set the overall rate so that the expected count equals ``n_events``."""
        self.log_scale.zero_()
        self.log_scale.fill_(float(np.log(n_events / self.integral(norm_boxes).item())))


@torch.no_grad()
def heldout_score(model, val_xyt, norm_boxes, weight):  # held-out: retenid@
    """Held-out log-likelihood per event of thinned events under ``weight · λ̂``."""
    val_xyt = torch.as_tensor(val_xyt, dtype=DTYPE)
    lam = weight * model.intensity(val_xyt)
    return ((torch.log(lam.clamp_min(1e-300)).sum() - weight * model.integral(norm_boxes)) / len(val_xyt)).item()


def thinning_split(n, p=0.8, seed=0):
    """Independent p-thinning: boolean mask of training events.

    For a Poisson process with intensity λ, the kept events form a Poisson process with
    intensity pλ and the others an independent one with intensity (1 − p)λ. A model fitted
    to the kept events estimates pλ, so the held-out events are scored under (q/p) λ̂.
    """
    return np.random.default_rng(seed).random(n) < p



def thinning_cv(xyt, norm_boxes, configs, n_splits=5, p=0.8, epochs=1000, lr=1e-2, eval_every=10,
                seed=0, log=print):
    """Random-thinning cross-validation over model/training configurations.

    Each config is a dict with model kwargs and optionally ``weight_decay``. Returns a list
    (one entry per config) with the mean held-out curve over splits, the best epoch of that
    mean curve and its score, plus the mean/sd training curve (log-likelihood per training
    event) and the per-split held-out curves (``split_val_ll``, for paired comparisons).
    """
    xyt = np.asarray(xyt)
    q = 1 - p
    results = []
    for ci, cfg in enumerate(configs):
        cfg = dict(cfg)
        wd = cfg.pop("weight_decay", 0.0)
        curves, train_curves = [], []
        for s in range(n_splits):  # Aquí es dónde hace el cross validation
            mask = thinning_split(len(xyt), p, seed=seed + s)
            torch.manual_seed(seed + 1000 * ci + s)
            model = BackgroundPoisson(**cfg)
            h = fit(model, xyt[mask], norm_boxes, epochs, lr, wd, val_xyt=xyt[~mask], val_weight=q / p,
                    eval_every=eval_every)
            curves.append(h["val_ll"])
            train_curves.append(h["train_ll"])
        mean = np.mean(curves, 0)  # Saca el promedio de la log-verosimilitud en val
        k = int(np.argmax(mean))
        res = dict(config=dict(cfg, weight_decay=wd), epochs=h["epoch"], mean_val_ll=mean.tolist(),
                   sd_val_ll=np.std(curves, 0).tolist(), best_epoch=h["epoch"][k], best_val_ll=float(mean[k]),
                   mean_train_ll=np.mean(train_curves, 0).tolist(), sd_train_ll=np.std(train_curves, 0).tolist(),
                   split_val_ll=np.asarray(curves).tolist())
        results.append(res)
        log(f"[{ci + 1}/{len(configs)}] {res['config']}: best held-out ll/event {res['best_val_ll']:.4f} "
            f"at epoch {res['best_epoch']}")
    return results
