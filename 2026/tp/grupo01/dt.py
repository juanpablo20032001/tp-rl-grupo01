"""Decision Transformer para recomendar (Chen et al., 2021).

Cada paso t del episodio aporta tres tokens, intercalados: R̂_t, s_t, a_t.

- R̂_t: retorno pendiente del episodio. Se proyecta con una capa lineal a partir de
  dos rasgos: R̂_t / 100 y el rating medio que falta, R̂_t / (T − t), centrado
  como (x − 3) / 2. El segundo es el mismo dato expresado por paso restante: le
  ahorra al modelo aprender una división.
- s_t: embedding del grupo (o «desconocido») más una proyección lineal del rating
  del paso anterior, r_{t-1}, y de un indicador «sin rating previo» (t = 0).
  No incluye r_t, que se revela recién después de mostrar a_t.
- a_t: embedding del ítem mostrado.

A los tres tokens del paso se les suma el mismo embedding de t y un embedding
del tipo de token. Una máscara causal hace que cada token vea sólo los
anteriores, y las logits de a_t salen del token s_t, que ya vio R̂_≤t, s_≤t y
a_<t pero no a_t. La capa de salida comparte pesos con el embedding de ítems.
Los episodios miden siempre 20 pasos, así que no hay padding.
"""

from __future__ import annotations

import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

from .comun import (
    HORIZON, N_GROUP_TOKENS, UNKNOWN_GROUP, Datos, episodes_to_tensors, evaluate_conditions,
    get_device, hide_groups, save_json, seen_before_mask, set_seed, versions,
)

RTG_SCALE = 100.0


class DecisionTransformer(nn.Module):
    def __init__(self, n_items: int, horizon: int = HORIZON, d_model: int = 128, n_layers: int = 3,
                 n_heads: int = 4, dropout: float = 0.1):
        super().__init__()
        self.n_items = n_items
        self.horizon = horizon
        self.pad_item = n_items  # relleno para el a_t que todavía no existe al recomendar
        self.rtg_proj = nn.Linear(2, d_model)
        self.state_proj = nn.Linear(2, d_model)
        self.group_emb = nn.Embedding(N_GROUP_TOKENS, d_model)
        self.item_emb = nn.Embedding(n_items + 1, d_model)
        self.step_emb = nn.Embedding(horizon, d_model)
        self.type_emb = nn.Embedding(3, d_model)  # 0 = R̂, 1 = s, 2 = a
        self.drop = nn.Dropout(dropout)
        layer = nn.TransformerEncoderLayer(d_model, n_heads, 4 * d_model, dropout, activation="gelu",
                                           batch_first=True, norm_first=True)
        self.transformer = nn.TransformerEncoder(layer, n_layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d_model)
        self.out_bias = nn.Parameter(torch.zeros(n_items))
        for emb in (self.group_emb, self.item_emb, self.step_emb, self.type_emb):
            nn.init.normal_(emb.weight, std=0.02)  # con N(0, 1) las logits iniciales son enormes

    def forward(self, rtg: torch.Tensor, items: torch.Tensor, prev_ratings: torch.Tensor,
                groups: torch.Tensor) -> torch.Tensor:
        """Logits (B, T, n_items) de a_t, calculadas desde el token s_t.

        rtg: (B, T) R̂_t. items: (B, T) a_t. prev_ratings: (B, T) r_{t-1}, con 0
        en t = 0 («sin rating previo»). groups: (B,) grupo o UNKNOWN_GROUP.
        """
        B, T = items.shape
        no_prev = prev_ratings <= 0
        state_feats = torch.stack([torch.where(no_prev, 0.0, (prev_ratings - 3.0) / 2.0),
                                   no_prev.float()], dim=-1)
        remaining = (self.horizon - torch.arange(T, device=rtg.device)).float()  # pasos que faltan, incluido t
        rtg_feats = torch.stack([rtg / RTG_SCALE, (rtg / remaining - 3.0) / 2.0], dim=-1)
        r_tok = self.rtg_proj(rtg_feats)
        s_tok = self.state_proj(state_feats) + self.group_emb(groups).unsqueeze(1)
        a_tok = self.item_emb(items)

        tokens = torch.stack([r_tok, s_tok, a_tok], dim=2)  # (B, T, 3, d)
        tokens = tokens + self.step_emb.weight[:T][None, :, None, :] + self.type_emb.weight[None, None]
        x = self.drop(tokens.reshape(B, 3 * T, -1))  # R̂_0, s_0, a_0, R̂_1, s_1, a_1, ...

        causal = nn.Transformer.generate_square_subsequent_mask(3 * T, device=x.device)
        h = self.transformer(x, mask=causal, is_causal=True)
        h_state = self.norm(h[:, 1::3])  # salidas de los tokens s_t: posiciones 1, 4, 7, ...
        return h_state @ self.item_emb.weight[: self.n_items].T + self.out_bias


def dt_batch(items: torch.Tensor, ratings: torch.Tensor, groups: torch.Tensor) -> dict[str, torch.Tensor]:
    """Entradas del DT a partir de episodios completos."""
    rtg = ratings.flip(1).cumsum(1).flip(1)  # R̂_t = r_t + ... + r_{T-1}
    prev = torch.zeros_like(ratings)
    prev[:, 1:] = ratings[:, :-1]
    return {"rtg": rtg, "items": items, "prev_ratings": prev, "groups": groups}


def dt_loss(model: DecisionTransformer, batch: dict[str, torch.Tensor], reduction: str = "mean") -> torch.Tensor:
    """Cross-entropy del ítem registrado, con los ítems ya mostrados enmascarados."""
    logits = model(batch["rtg"], batch["items"], batch["prev_ratings"], batch["groups"])
    logits = logits.masked_fill(seen_before_mask(batch["items"], model.n_items), float("-inf"))
    loss = F.cross_entropy(logits.reshape(-1, model.n_items), batch["items"].reshape(-1), reduction="none")
    return loss.mean() if reduction == "mean" else loss.view_as(batch["items"].float())


def policy_inputs(groups: np.ndarray, items_seen: np.ndarray, ratings_seen: np.ndarray,
                  target: float, pad_item: int) -> dict[str, np.ndarray]:
    """Secuencia de largo t + 1 para recomendar en el paso t.

    R̂_k = objetivo − suma de los ratings revelados antes de k (incluido el warm-up).
    En la posición de a_t va un relleno: la salida de s_t no lo ve.
    """
    B = items_seen.shape[0]
    cum = np.concatenate([np.zeros((B, 1)), np.cumsum(ratings_seen, axis=1)], axis=1)
    return {
        "rtg": target - cum,
        "items": np.concatenate([items_seen, np.full((B, 1), pad_item)], axis=1),
        "prev_ratings": np.concatenate([np.zeros((B, 1)), ratings_seen], axis=1),
        "groups": np.where(groups < 0, UNKNOWN_GROUP, groups),
    }


class DTPolicy:
    """Política del protocolo a partir de un DT y un retorno objetivo (para 20 pasos)."""

    def __init__(self, model: DecisionTransformer, target_return: float, device: torch.device | None = None):
        self.device = device or next(model.parameters()).device
        self.model = model.to(self.device).eval()
        self.target = float(target_return)

    @torch.no_grad()
    def batch_scores(self, groups: np.ndarray, items_seen: np.ndarray, ratings_seen: np.ndarray) -> np.ndarray:
        t = items_seen.shape[1]
        x = policy_inputs(groups, items_seen, ratings_seen, self.target, self.model.pad_item)
        dev = self.device
        logits = self.model(torch.as_tensor(x["rtg"], dtype=torch.float32, device=dev),
                            torch.as_tensor(x["items"], dtype=torch.long, device=dev),
                            torch.as_tensor(x["prev_ratings"], dtype=torch.float32, device=dev),
                            torch.as_tensor(x["groups"], dtype=torch.long, device=dev))[:, t]
        if t > 0:  # los ya mostrados no pueden elegirse (el protocolo también los descarta)
            logits.scatter_(1, torch.as_tensor(items_seen, dtype=torch.long, device=dev), float("-inf"))
        return logits.double().cpu().numpy()


# ---------------------------------------------------------------- entrenamiento


@dataclass
class DTConfig:
    logs: str = "random"
    seed: int = 0
    d_model: int = 128
    n_layers: int = 3
    n_heads: int = 4
    dropout: float = 0.1
    lr: float = 1e-3
    weight_decay: float = 0.01
    batch_size: int = 256
    epochs: int = 20
    grad_clip: float = 1.0
    hide_group_frac: float = 0.3
    monitor_every: int = 4          # cada cuántas épocas se mide el protocolo en validación
    monitor_target: float = 88.0    # retorno pedido para ese monitoreo (percentil 90 de train)


def uniform_ce(n_items: int, horizon: int = HORIZON) -> float:
    """Cross-entropy de elegir uniforme entre los ítems no mostrados, promediada en t."""
    return float(np.mean([np.log(n_items - t) for t in range(horizon)]))


@torch.no_grad()
def eval_ce(model: DecisionTransformer, tensors: dict[str, torch.Tensor], hide: bool, bs: int = 2048) -> float:
    model.eval()
    total, count = 0.0, 0
    n = tensors["items"].shape[0]
    for i in range(0, n, bs):
        groups = tensors["groups"][i:i + bs]
        if hide:
            groups = torch.full_like(groups, UNKNOWN_GROUP)
        batch = dt_batch(tensors["items"][i:i + bs], tensors["ratings"][i:i + bs], groups)
        loss = dt_loss(model, batch, reduction="none")
        total += float(loss.sum())
        count += loss.numel()
    return total / count


def train_dt(cfg: DTConfig, datos: Datos, out_dir: Path, log=print) -> tuple[DecisionTransformer, pd.DataFrame]:
    """Entrena con AdamW + OneCycle y guarda el checkpoint de menor CE en validación."""
    set_seed(cfg.seed)
    dev = get_device()
    tr = episodes_to_tensors(datos.train_eps, dev)
    va = episodes_to_tensors(datos.val_eps, dev)
    model = DecisionTransformer(datos.n_items, HORIZON, cfg.d_model, cfg.n_layers, cfg.n_heads, cfg.dropout).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    n = tr["items"].shape[0]
    steps_per_epoch = -(-n // cfg.batch_size)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=cfg.lr, total_steps=cfg.epochs * steps_per_epoch,
                                                pct_start=0.1)
    gen = torch.Generator().manual_seed(cfg.seed)

    epochs, steps = [], []
    best, best_state, best_epoch = float("inf"), None, 0
    start = time.time()
    # La atención «memory efficient» de CUDA no es determinista en el backward; la estándar sí.
    with sdpa_kernel(SDPBackend.MATH):
        model, curves, steps, best, best_epoch = _dt_epochs(cfg, datos, model, opt, sched, gen, tr, va, n, dev, log)
    curves = pd.DataFrame(curves)
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), out_dir / "checkpoint.pt")
    curves.to_csv(out_dir / "curves.csv", index=False)
    pd.DataFrame(steps).to_csv(out_dir / "curves_steps.csv", index=False)
    save_json({"config": asdict(cfg), "best_epoch": best_epoch, "best_val_ce": best,
               "uniform_ce": uniform_ce(datos.n_items), "n_params": sum(p.numel() for p in model.parameters()),
               "train_episodes": int(n), "val_episodes": int(va["items"].shape[0]),
               "train_seconds": time.time() - start, "versions": versions()}, out_dir / "config.json")
    return model, curves


def _dt_epochs(cfg, datos, model, opt, sched, gen, tr, va, n, dev, log):
    epochs, steps = [], []
    best, best_state, best_epoch = float("inf"), None, 0
    start = time.time()
    for epoch in range(1, cfg.epochs + 1):
        model.train()
        step_losses = []
        for idx in torch.randperm(n, generator=gen).split(cfg.batch_size):
            idx = idx.to(dev)
            groups = hide_groups(tr["groups"][idx], cfg.hide_group_frac, gen)
            loss = dt_loss(model, dt_batch(tr["items"][idx], tr["ratings"][idx], groups))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
            opt.step()
            sched.step()
            step_losses.append(loss.detach())
        step_losses = torch.stack(step_losses).cpu().numpy()
        steps += [{"epoch": epoch, "step": len(steps) + i + 1, "train_loss": float(v)}
                  for i, v in enumerate(step_losses)]

        row = {"epoch": epoch, "train_loss": float(step_losses.mean()),
               "val_ce_visible": eval_ce(model, va, hide=False), "val_ce_hidden": eval_ce(model, va, hide=True),
               "lr_end": sched.get_last_lr()[0], "seconds": time.time() - start}
        if cfg.monitor_every and (epoch % cfg.monitor_every == 0 or epoch == 1):
            res = evaluate_conditions({"dt": DTPolicy(model, cfg.monitor_target)}, datos.val_users,
                                      datos.n_items, conditions=((0, True), (0, False)), seeds=(0,))
            norm = res.groupby("group_visible")["normalized"].mean()
            row["val_norm_visible"], row["val_norm_hidden"] = float(norm[True]), float(norm[False])
            model.train()
        val_ce = (row["val_ce_visible"] + row["val_ce_hidden"]) / 2
        if val_ce < best:
            best, best_epoch = val_ce, epoch
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        epochs.append(row)
        log(f"[DT {cfg.logs} s{cfg.seed}] época {epoch:2d}  train {row['train_loss']:.4f}  "
            f"val {row['val_ce_visible']:.4f}/{row['val_ce_hidden']:.4f}  "
            + (f"norm val {row['val_norm_visible']:.3f}/{row['val_norm_hidden']:.3f}  " if "val_norm_visible" in row else "")
            + f"{row['seconds']:.0f}s")

    model.load_state_dict(best_state)
    model.eval()
    return model, epochs, steps, best, best_epoch
