"""Implicit Q-Learning para recomendar (Kostrikov, Nair y Levine, 2022).

Tres redes, cada una con su propio codificador del estado:

- V(s): regresión de expectil τ sobre Q̄(s, a) de las acciones registradas.
- Q(s, a): diferencias temporales con r + γ·V(s'); en el último paso, sólo r.
- π(a | s): regresión ponderada por ventaja (AWR), con pesos exp(β·(Q̄ − V)) truncados.

Q̄ es la red objetivo: una copia de Q actualizada con promedio de Polyak.

Estado s_t = (grupo o «desconocido», pares (ítem, rating) revelados antes de t, t).
Un GRU recorre los pares; su estado inicial es el embedding del grupo. Para un
episodio de T pasos devuelve T + 1 estados: h_0 (historial vacío) ... h_T
(estado final, que sólo usa V en el objetivo del último paso no terminal).

Recompensa: (rating − 3) / 2, en [−1, 1]. No cambia qué acción es mejor, pero
fija la escala de Q, V y las ventajas, y por lo tanto el efecto de β.
"""

from __future__ import annotations

import copy
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

from .comun import (
    HORIZON, N_GROUP_TOKENS, UNKNOWN_GROUP, Datos, episodes_to_tensors, evaluate_conditions,
    get_device, hide_groups, save_json, seen_before_mask, set_seed, versions,
)


def reward(ratings: torch.Tensor) -> torch.Tensor:
    return (ratings - 3.0) / 2.0


class StateEncoder(nn.Module):
    """(grupo, historial de L pares) -> L + 1 estados de dimensión d."""

    def __init__(self, n_items: int, d: int = 128, horizon: int = HORIZON):
        super().__init__()
        self.item = nn.Embedding(n_items, d)
        self.rating = nn.Linear(1, d)
        self.group = nn.Embedding(N_GROUP_TOKENS, d)
        self.step = nn.Embedding(horizon + 1, d)
        self.gru = nn.GRU(d, d, batch_first=True)
        self.mlp = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, d), nn.GELU())

    def forward(self, items: torch.Tensor, ratings: torch.Tensor, groups: torch.Tensor) -> torch.Tensor:
        B, L = items.shape
        g = self.group(groups)  # (B, d)
        h = g.unsqueeze(1)  # h_0: historial vacío
        if L > 0:
            x = self.item(items) + self.rating(reward(ratings).unsqueeze(-1))
            out, _ = self.gru(x, g.unsqueeze(0).contiguous())
            h = torch.cat([h, out], dim=1)  # h_k resume los pares 0..k-1
        h = h + self.step.weight[: L + 1].unsqueeze(0) + g.unsqueeze(1)
        return self.mlp(h)


class Head(nn.Module):
    def __init__(self, n_items: int, out_dim: int, d: int):
        super().__init__()
        self.encoder = StateEncoder(n_items, d)
        self.out = nn.Linear(d, out_dim)

    def forward(self, items, ratings, groups) -> torch.Tensor:
        return self.out(self.encoder(items, ratings, groups))  # (B, L + 1, out_dim)


class IQL(nn.Module):
    def __init__(self, n_items: int, d: int = 128):
        super().__init__()
        self.n_items = n_items
        self.q = Head(n_items, n_items, d)   # Q(s, ·) para todos los ítems
        self.v = Head(n_items, 1, d)
        self.pi = Head(n_items, n_items, d)  # logits de π(· | s)
        self.q_target = copy.deepcopy(self.q).requires_grad_(False)

    @torch.no_grad()
    def update_target(self, polyak: float) -> None:
        for p_t, p in zip(self.q_target.parameters(), self.q.parameters()):
            p_t.lerp_(p, polyak)  # Q̄ ← (1 − λ)·Q̄ + λ·Q


def expectile_loss(diff: torch.Tensor, tau: float) -> torch.Tensor:
    """|τ − 1(u < 0)|·u², con u = Q̄ − V. Con τ > 0,5 pesa más quedarse por debajo."""
    weight = torch.where(diff < 0, 1.0 - tau, tau)
    return (weight * diff.pow(2)).mean()


def iql_losses(model: IQL, items: torch.Tensor, ratings: torch.Tensor, groups: torch.Tensor,
               gamma: float, tau: float, beta: float, max_weight: float = 100.0) -> dict[str, torch.Tensor]:
    B, T = items.shape
    r = reward(ratings)
    not_done = torch.ones_like(r)
    not_done[:, -1] = 0.0  # el último paso es terminal: su objetivo es sólo r
    a = items.unsqueeze(-1)

    with torch.no_grad():
        q_obj = model.q_target(items, ratings, groups)[:, :T].gather(-1, a).squeeze(-1)  # Q̄(s_t, a_t)

    v_all = model.v(items, ratings, groups).squeeze(-1)  # V(s_0) ... V(s_T): (B, T + 1)
    loss_v = expectile_loss(q_obj - v_all[:, :T], tau)

    q = model.q(items, ratings, groups)[:, :T].gather(-1, a).squeeze(-1)
    td_target = r + gamma * not_done * v_all[:, 1:].detach()  # sin gradiente hacia V
    loss_q = F.mse_loss(q, td_target)

    adv = (q_obj - v_all[:, :T]).detach()
    weights = torch.exp(beta * adv).clamp(max=max_weight)  # sin gradiente, truncados
    logits = model.pi(items, ratings, groups)[:, :T]
    logits = logits.masked_fill(seen_before_mask(items, model.n_items), float("-inf"))
    nll = F.cross_entropy(logits.reshape(-1, model.n_items), items.reshape(-1), reduction="none").view(B, T)
    loss_pi = (weights * nll).mean()

    return {"v": loss_v, "q": loss_q, "pi": loss_pi,
            "weights": weights, "adv": adv, "td_target": td_target.detach(), "nll": nll.detach()}


class IQLPolicy:
    """Recomienda con las logits de π (`mode="pi"`) o con el máximo de Q (`mode="q"`)."""

    def __init__(self, model: IQL, mode: str = "pi", device: torch.device | None = None):
        assert mode in ("pi", "q")
        self.device = device or next(model.parameters()).device
        self.model = model.to(self.device).eval()
        self.mode = mode

    @torch.no_grad()
    def batch_scores(self, groups: np.ndarray, items_seen: np.ndarray, ratings_seen: np.ndarray) -> np.ndarray:
        dev = self.device
        net = self.model.pi if self.mode == "pi" else self.model.q
        g = np.where(groups < 0, UNKNOWN_GROUP, groups)
        out = net(torch.as_tensor(items_seen, dtype=torch.long, device=dev),
                  torch.as_tensor(ratings_seen, dtype=torch.float32, device=dev),
                  torch.as_tensor(g, dtype=torch.long, device=dev))[:, -1]  # estado actual
        if items_seen.shape[1] > 0:  # sólo se comparan ítems disponibles
            out.scatter_(1, torch.as_tensor(items_seen, dtype=torch.long, device=dev), float("-inf"))
        return out.double().cpu().numpy()


# ---------------------------------------------------------------- entrenamiento


@dataclass
class IQLConfig:
    logs: str = "random"
    seed: int = 0
    gamma: float = 0.9
    tau: float = 0.7
    beta: float = 3.0
    d_model: int = 128
    lr: float = 3e-4
    batch_size: int = 256
    epochs: int = 20
    polyak: float = 0.005
    max_weight: float = 100.0
    grad_clip: float = 1.0
    hide_group_frac: float = 0.3
    monitor_every: int = 4

    @property
    def tag(self) -> str:
        return f"g{self.gamma:g}_tau{self.tau:g}_b{self.beta:g}"


def train_iql(cfg: IQLConfig, datos: Datos, out_dir: Path, log=print) -> tuple[IQL, pd.DataFrame]:
    """Entrena V, Q y π con un optimizador Adam cada una. Guarda el modelo de la última época."""
    set_seed(cfg.seed)
    dev = get_device()
    tr = episodes_to_tensors(datos.train_eps, dev)
    model = IQL(datos.n_items, cfg.d_model).to(dev)
    opts = {k: torch.optim.Adam(getattr(model, k).parameters(), lr=cfg.lr) for k in ("q", "v", "pi")}
    n = tr["items"].shape[0]
    gen = torch.Generator().manual_seed(cfg.seed)

    epochs, steps = [], []
    start = time.time()
    for epoch in range(1, cfg.epochs + 1):
        model.train()
        acc = []
        for idx in torch.randperm(n, generator=gen).split(cfg.batch_size):
            idx = idx.to(dev)
            groups = hide_groups(tr["groups"][idx], cfg.hide_group_frac, gen)
            out = iql_losses(model, tr["items"][idx], tr["ratings"][idx], groups,
                             cfg.gamma, cfg.tau, cfg.beta, cfg.max_weight)
            for o in opts.values():
                o.zero_grad(set_to_none=True)
            # cada pérdida sólo llega a su red: se puede sumar y hacer un solo backward
            (out["v"] + out["q"] + out["pi"]).backward()
            for k, o in opts.items():
                nn.utils.clip_grad_norm_(getattr(model, k).parameters(), cfg.grad_clip)
                o.step()
            model.update_target(cfg.polyak)
            w = out["weights"]
            acc.append(torch.stack([out["v"].detach(), out["q"].detach(), out["pi"].detach(), w.mean(),
                                    (w >= cfg.max_weight).float().mean(), out["adv"].mean(), out["adv"].std()]))
        acc = torch.stack(acc).cpu().numpy()
        names = ["loss_v", "loss_q", "loss_pi", "awr_weight_mean", "awr_clipped_frac", "adv_mean", "adv_std"]
        steps += [{"epoch": epoch, "step": len(steps) + i + 1, **dict(zip(names, map(float, v)))}
                  for i, v in enumerate(acc)]
        row = {"epoch": epoch, **dict(zip(names, map(float, acc.mean(0)))), "seconds": time.time() - start}
        if cfg.monitor_every and (epoch % cfg.monitor_every == 0 or epoch == 1):
            res = evaluate_conditions({"pi": IQLPolicy(model, "pi"), "q": IQLPolicy(model, "q")},
                                      datos.val_users, datos.n_items, conditions=((0, True), (0, False)), seeds=(0,))
            norm = res.groupby(["policy", "group_visible"])["normalized"].mean()
            for mode in ("pi", "q"):
                row[f"val_norm_{mode}_visible"] = float(norm[(mode, True)])
                row[f"val_norm_{mode}_hidden"] = float(norm[(mode, False)])
            model.train()
        epochs.append(row)
        log(f"[IQL {cfg.logs} {cfg.tag} s{cfg.seed}] época {epoch:2d}  V {row['loss_v']:.4f}  Q {row['loss_q']:.4f}  "
            f"π {row['loss_pi']:.3f}  peso {row['awr_weight_mean']:.2f} (trunc {row['awr_clipped_frac']:.3f})  "
            + (f"norm val π {row['val_norm_pi_visible']:.3f}/{row['val_norm_pi_hidden']:.3f} "
               f"Q {row['val_norm_q_visible']:.3f}/{row['val_norm_q_hidden']:.3f}  " if "val_norm_pi_visible" in row else "")
            + f"{row['seconds']:.0f}s")

    model.eval()
    curves = pd.DataFrame(epochs)
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), out_dir / "checkpoint.pt")
    curves.to_csv(out_dir / "curves.csv", index=False)
    pd.DataFrame(steps).to_csv(out_dir / "curves_steps.csv", index=False)
    save_json({"config": asdict(cfg), "tag": cfg.tag, "n_params": sum(p.numel() for p in model.parameters()),
               "train_episodes": int(n), "train_seconds": time.time() - start, "versions": versions()},
              out_dir / "config.json")
    return model, curves
