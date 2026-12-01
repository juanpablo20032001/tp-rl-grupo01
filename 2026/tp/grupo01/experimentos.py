"""Experimentos del Grupo 01, con resultados guardados en `outputs/grupo01/`.

Uso, desde `2026/tp`:

    python -m grupo01.experimentos todo        # todo, en orden (≈ 1,5 h con GPU)
    python -m grupo01.experimentos dt          # DT con logs random
    python -m grupo01.experimentos iql         # barrido y modelos finales de IQL (random)
    python -m grupo01.experimentos mixto       # DT, IQL y líneas base con logs mixto

Cada función guarda lo que calcula y, si ya existe con la misma configuración,
lo lee en vez de recalcularlo. El notebook usa estas mismas funciones.

Selección (siempre en validación, con el protocolo):
- DT: retorno pedido con mejor normalizado medio en las 4 condiciones y 3 semillas.
- IQL: (γ, τ, β) cuya π tiene mejor normalizado medio en las 4 condiciones (semilla 0).
Test se usa sólo con lo elegido, más el barrido de retornos pedidos del DT
(análisis de return conditioning) y la comparación γ = 0 frente a γ > 0.
"""

from __future__ import annotations

import subprocess
import sys
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from protocolo.evaluar import evaluate
from protocolo.logs import PRESETS, PreviousSystem
from protocolo.simulador import SessionConfig

from .comun import (
    CONDITIONS, EVAL_SEEDS, HORIZON, OUT_DIR, TP_DIR, Datos, baseline_summary, cached_eval, cargar_datos,
    evaluate_conditions, get_device, load_json, read_protocol_sessions, save_json, seed_summary,
)
from .dt import DecisionTransformer, DTConfig, DTPolicy, train_dt
from .iql import IQL, IQLConfig, IQLPolicy, train_iql

DATASET = "goodreads"
TRAIN_SEEDS = (0, 1, 2)
DT_BASE = DTConfig(epochs=15)
IQL_BASE = IQLConfig(epochs=20)
IQL_GRID = [(g, t, b) for g in (0.0, 0.9) for t in (0.7, 0.9) for b in (3.0, 10.0)]

_DATOS: dict[str, Datos] = {}


def datos(logs: str) -> Datos:
    if logs not in _DATOS:
        _DATOS[logs] = cargar_datos(logs, DATASET)
    return _DATOS[logs]


def train_returns(d: Datos) -> np.ndarray:
    return d.train_eps.ratings.sum(1)


# ---------------------------------------------------------------- Decision Transformer


def dt_config(logs: str, seed: int) -> DTConfig:
    p90 = float(np.percentile(train_returns(datos(logs)), 90))
    return replace(DT_BASE, logs=logs, seed=seed, monitor_target=p90)


def dt_dir(logs: str, seed: int) -> Path:
    return OUT_DIR / logs / "dt" / f"seed{seed}"


def dt_model(logs: str, seed: int, log=print) -> tuple[DecisionTransformer, pd.DataFrame]:
    cfg, d, out = dt_config(logs, seed), datos(logs), dt_dir(logs, seed)
    if (out / "checkpoint.pt").exists() and load_json(out / "config.json")["config"] == asdict(cfg):
        model = DecisionTransformer(d.n_items, HORIZON, cfg.d_model, cfg.n_layers, cfg.n_heads, cfg.dropout)
        model.load_state_dict(torch.load(out / "checkpoint.pt", map_location=get_device()))
        return model.to(get_device()).eval(), pd.read_csv(out / "curves.csv")
    return train_dt(cfg, d, out, log)


def dt_targets(logs: str) -> list[float]:
    """Percentiles 10, 25, 50, 75, 90 y 99 de los retornos de train, el máximo y dos valores por encima."""
    r = train_returns(datos(logs))
    pct = np.percentile(r, [10, 25, 50, 75, 90, 99]).round().tolist()
    mx = float(r.max())
    return sorted(set(pct + [mx, mx + 10, mx + 30]))


def _dt_sweep(logs: str, split: str, targets: list[float], log=print) -> pd.DataFrame:
    d = datos(logs)
    users = d.val_users if split == "val" else d.test_users
    frames = []
    for seed in TRAIN_SEEDS:
        model, _ = dt_model(logs, seed, log)
        policies = {f"dt_R{t:g}": DTPolicy(model, t) for t in targets}
        df = evaluate_conditions(policies, users, d.n_items)
        df["target"] = df["policy"].str.slice(4).astype(float)
        frames.append(df.assign(train_seed=seed, policy="dt"))
        log(f"[DT {logs}] barrido de retornos en {split}, semilla {seed}: listo")
    return pd.concat(frames, ignore_index=True)


def dt_val_sweep(logs: str, log=print) -> pd.DataFrame:
    targets = dt_targets(logs)
    return cached_eval(OUT_DIR / logs / "dt" / "val_targets.csv.gz", lambda: _dt_sweep(logs, "val", targets, log))


def dt_selection(logs: str, log=print) -> dict:
    path = OUT_DIR / logs / "dt" / "seleccion.json"
    if path.exists():
        return load_json(path)
    sweep = dt_val_sweep(logs, log)
    by_target = sweep.groupby("target")["normalized"].mean()
    sel = {"target": float(by_target.idxmax()), "val_normalized": by_target.round(4).to_dict(),
           "criterio": "mayor normalizado medio en validación (4 condiciones, 3 semillas de entrenamiento)"}
    save_json(sel, path)
    return sel


def dt_test_sweep(logs: str, log=print) -> pd.DataFrame:
    """Return conditioning en test: todos los retornos pedidos, para el análisis de la sección 4."""
    targets = dt_targets(logs)
    return cached_eval(OUT_DIR / logs / "dt" / "test_targets.csv.gz", lambda: _dt_sweep(logs, "test", targets, log))


def dt_test(logs: str, log=print) -> pd.DataFrame:
    """Sesiones de test del DT con el retorno elegido en validación."""
    target = dt_selection(logs, log)["target"]
    df = dt_test_sweep(logs, log)
    return df[df["target"] == target].assign(policy="dt")


# ---------------------------------------------------------------- IQL


def iql_dir(cfg: IQLConfig) -> Path:
    return OUT_DIR / cfg.logs / "iql" / cfg.tag / f"seed{cfg.seed}"


def iql_model(cfg: IQLConfig, log=print) -> tuple[IQL, pd.DataFrame]:
    out, d = iql_dir(cfg), datos(cfg.logs)
    if (out / "checkpoint.pt").exists() and load_json(out / "config.json")["config"] == asdict(cfg):
        model = IQL(d.n_items, cfg.d_model)
        model.load_state_dict(torch.load(out / "checkpoint.pt", map_location=get_device()))
        return model.to(get_device()).eval(), pd.read_csv(out / "curves.csv")
    return train_iql(cfg, d, out, log)


def iql_config(logs: str, gamma: float, tau: float, beta: float, seed: int = 0) -> IQLConfig:
    return replace(IQL_BASE, logs=logs, gamma=gamma, tau=tau, beta=beta, seed=seed)


def _iql_eval(cfg: IQLConfig, split: str, log=print) -> pd.DataFrame:
    d = datos(cfg.logs)
    users = d.val_users if split == "val" else d.test_users
    path = iql_dir(cfg) / f"{split}_eval.csv.gz"

    def make():
        model, _ = iql_model(cfg, log)
        df = evaluate_conditions({"iql_pi": IQLPolicy(model, "pi"), "iql_q": IQLPolicy(model, "q")}, users, d.n_items)
        return df.assign(train_seed=cfg.seed, tag=cfg.tag, gamma=cfg.gamma, tau=cfg.tau, beta=cfg.beta)
    return cached_eval(path, make)


def iql_val_sweep(logs: str = "random", log=print) -> pd.DataFrame:
    frames = [_iql_eval(iql_config(logs, g, t, b), "val", log) for g, t, b in IQL_GRID]
    return pd.concat(frames, ignore_index=True)


def iql_selection(log=print) -> dict:
    """Elegido con los logs random; con mixto se usa la misma configuración."""
    path = OUT_DIR / "random" / "iql" / "seleccion.json"
    if path.exists():
        return load_json(path)
    sweep = iql_val_sweep("random", log)
    pi = sweep[sweep["policy"] == "iql_pi"].groupby(["gamma", "tau", "beta"])["normalized"].mean()
    best = pi.idxmax()
    per_gamma = {f"{g:g}": list(pi.xs(g, level="gamma").idxmax()) for g in sorted(pi.index.get_level_values(0).unique())}
    sel = {"gamma": best[0], "tau": best[1], "beta": best[2],
           "mejor_por_gamma": {g: {"tau": v[0], "beta": v[1]} for g, v in per_gamma.items()},
           "val_normalized_pi": {f"g{k[0]:g}_tau{k[1]:g}_b{k[2]:g}": round(v, 4) for k, v in pi.items()},
           "criterio": "mayor normalizado medio de π en validación (4 condiciones, semilla 0)"}
    save_json(sel, path)
    return sel


def iql_final_configs(logs: str, log=print) -> dict[str, tuple[float, float, float]]:
    """Configuraciones que se entrenan con 3 semillas y se evalúan en test."""
    sel = iql_selection(log)
    if logs != "random":
        return {"elegida": (sel["gamma"], sel["tau"], sel["beta"])}
    out = {}
    for g, v in sel["mejor_por_gamma"].items():
        out[f"gamma={g}"] = (float(g), v["tau"], v["beta"])
    return out


def iql_test(logs: str, log=print) -> pd.DataFrame:
    frames = []
    for name, (g, t, b) in iql_final_configs(logs, log).items():
        for seed in TRAIN_SEEDS:
            frames.append(_iql_eval(iql_config(logs, g, t, b, seed), "test", log).assign(config=name))
    return pd.concat(frames, ignore_index=True)


def iql_chosen_test(logs: str, log=print) -> pd.DataFrame:
    """Sesiones de test de la configuración elegida en validación."""
    sel = iql_selection(log)
    df = iql_test(logs, log)
    return df[(df["gamma"] == sel["gamma"]) & (df["tau"] == sel["tau"]) & (df["beta"] == sel["beta"])]


# ---------------------------------------------------------------- líneas base y referencias


def baselines(logs: str, split: str = "test") -> pd.DataFrame:
    """Líneas base del protocolo (`protocolo.evaluar`), ajustadas con los mismos logs."""
    out = TP_DIR / "outputs" / ("baselines_goodreads" if logs == "random" else f"baselines_goodreads_{logs}")
    if split == "val":
        out = OUT_DIR / logs / "baselines_val"
    if not (out / "sesiones.csv").exists():
        cmd = [sys.executable, "-m", "protocolo.evaluar", "--dataset", DATASET, "--logs", logs,
               "--split", split, "--output", str(out)]
        res = subprocess.run(cmd, cwd=TP_DIR, capture_output=True, text=True, encoding="utf-8")
        if res.returncode != 0:
            raise RuntimeError(f"Falló {' '.join(cmd)}:\n{res.stderr}")
    return read_protocol_sessions(out / "sesiones.csv")


def behavior_policy(logs: str) -> pd.DataFrame:
    """Política que generó los logs `mixto`: el sistema anterior con ε al azar por sesión.

    Se evalúa cada ε del preset con el protocolo oficial y se promedian por
    usuario: es el rendimiento esperado de sortear ε en cada sesión.
    """
    path = OUT_DIR / logs / "politica_registro.csv.gz"
    epsilons, temperature = PRESETS[logs]
    d = datos(logs)

    def make():
        frames = []
        for eps in epsilons:
            for warmup, visible in CONDITIONS:
                pol = PreviousSystem.fit(d.train_users, d.n_items, eps, temperature, np.random.default_rng(0))
                cfg = SessionConfig(horizon=HORIZON, warmup=warmup, group_visible=visible)
                df = evaluate(pol, d.test_users, d.n_items, cfg, EVAL_SEEDS)
                frames.append(df.assign(epsilon=eps, warmup=warmup, group_visible=visible))
        return pd.concat(frames, ignore_index=True)
    df = cached_eval(path, make)
    keys = ["user_id", "group", "seed", "warmup", "group_visible"]
    return df.groupby(keys, as_index=False).mean(numeric_only=True).drop(columns="epsilon").assign(
        policy="politica_registro_mixto")


# ---------------------------------------------------------------- tablas


def model_results(logs: str, log=print) -> pd.DataFrame:
    """Sesiones de test de los modelos finales, con la columna `train_seed`."""
    frames = [dt_test(logs, log).assign(policy="dt")]
    iql = iql_chosen_test(logs, log)
    frames.append(iql.assign(policy=iql["policy"].map({"iql_pi": "iql_pi", "iql_q": "iql_max_q"})))
    if logs == "random":
        sel = iql_selection(log)
        other = iql_test(logs, log)
        other = other[other["gamma"] != sel["gamma"]]
        g = other["gamma"].iloc[0]
        frames.append(other.assign(policy=other["policy"].map(
            {"iql_pi": f"iql_pi_gamma{g:g}", "iql_q": f"iql_max_q_gamma{g:g}"})))
    cols = ["user_id", "group", "seed", "train_seed", "policy", "warmup", "group_visible",
            "return", "full_return", "hit_rate", "normalized", "ndcg@10", "precision@10"]
    return pd.concat([f[cols] for f in frames], ignore_index=True)


BASELINE_ORDER = ["random", "popularity", "item_mean", "group_mean", "group_posterior",
                  "sistema_anterior_eps0", "politica_registro_mixto", "dt", "iql_pi", "iql_max_q"]


def summary_table(logs: str, metric: str = "normalized", log=print) -> pd.DataFrame:
    """Media, desvío entre semillas e IC 95 % por usuario, por política y condición."""
    base = baselines(logs)
    if logs != "random":
        base = pd.concat([base, behavior_policy(logs)], ignore_index=True)
    parts = [baseline_summary(base, metric), seed_summary(model_results(logs, log), metric)]
    table = pd.concat(parts).reset_index()
    order = BASELINE_ORDER + sorted(set(table["policy"]) - set(BASELINE_ORDER))
    table["policy"] = pd.Categorical(table["policy"], [p for p in order if p in set(table["policy"])], ordered=True)
    return table.sort_values(["policy", "warmup", "group_visible"], ascending=[True, True, False]).reset_index(drop=True)


def wide_table(table: pd.DataFrame, decimals: int = 3) -> pd.DataFrame:
    """Una fila por política y una columna por condición: «media ± desvío [± IC 95 %]»."""
    def fmt(r):
        s = f"{r.media:.{decimals}f}"
        if not np.isnan(r.desvio_semillas):
            s += f" ± {r.desvio_semillas:.{decimals}f}"
        return s + f" [±{r.ic95_usuarios:.{decimals}f}]"
    names = {(0, True): "visible", (0, False): "oculto", (5, True): "warm-up 5, visible",
             (5, False): "warm-up 5, oculto"}
    t = table.assign(condicion=[names[(w, v)] for w, v in zip(table.warmup, table.group_visible)],
                     celda=table.apply(fmt, axis=1))
    return t.pivot(index="policy", columns="condicion", values="celda")[list(names.values())]


# ---------------------------------------------------------------- CLI


def run_dt(logs: str) -> None:
    for seed in TRAIN_SEEDS:
        dt_model(logs, seed)
    print(dt_selection(logs))
    dt_test_sweep(logs)


def run_iql() -> None:
    iql_val_sweep("random")
    print(iql_selection())
    iql_test("random")


def run_mixto() -> None:
    baselines("mixto")
    behavior_policy("mixto")
    run_dt("mixto")
    iql_test("mixto")


def main() -> None:
    stage = sys.argv[1] if len(sys.argv) > 1 else "todo"
    if stage in ("dt", "todo"):
        run_dt("random")
    if stage in ("iql", "todo"):
        run_iql()
    if stage in ("mixto", "todo"):
        run_mixto()
    if stage in ("val", "todo"):
        baselines("random", "val")
        baselines("mixto", "val")
    for logs in ("random", "mixto") if stage == "todo" else ():
        with pd.option_context("display.width", 250, "display.max_columns", 10):
            print(f"\n=== {logs} ===")
            print(wide_table(summary_table(logs)))


if __name__ == "__main__":
    main()
