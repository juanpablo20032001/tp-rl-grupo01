"""Utilidades comunes: semillas, datos en tensores y evaluación por lotes.

La evaluación por lotes (`evaluate_batched`) reproduce `protocolo.evaluar.evaluate`
sesión por sesión: usa las mismas clases y funciones del protocolo (`Session`,
`choose`, `session_bounds`, `ranking_metrics`, `normalized_score`) y el mismo
generador aleatorio por sesión. La única diferencia es que avanza todas las
sesiones a la vez, paso a paso, y le pide a la política los puntajes de todas
juntas. Así un modelo neuronal hace una pasada por paso en lugar de una por
sesión. `tests/test_grupo01.py` y el notebook verifican que los resultados
coinciden con los de `evaluate`.
"""

from __future__ import annotations

import json
import os
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterable, Protocol

# Necesario para que cuBLAS sea determinista; debe fijarse antes del primer uso de la GPU.
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402

from protocolo.datos import (  # noqa: E402
    RELEVANCE_THRESHOLD, Episodes, User, load_test, load_train, num_items, split_by_user,
)
from protocolo.logs import logged_episodes, logs_cache  # noqa: E402
from protocolo.metricas import normalized_score, ranking_metrics, session_bounds, summarize  # noqa: E402
from protocolo.simulador import Session, SessionConfig, choose  # noqa: E402

TP_DIR = Path(__file__).resolve().parents[1]
OUT_DIR = TP_DIR / "outputs" / "grupo01"

HORIZON = 20
N_GROUPS = 8
UNKNOWN_GROUP = N_GROUPS  # índice del token «grupo desconocido»
N_GROUP_TOKENS = N_GROUPS + 1
# (warmup, grupo visible): las tres condiciones del protocolo; warm-up 5 con y sin grupo
CONDITIONS: tuple[tuple[int, bool], ...] = ((0, True), (0, False), (5, True), (5, False))
EVAL_SEEDS = (0, 1, 2)


def get_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def set_seed(seed: int) -> None:
    """Fija las semillas de Python, NumPy y PyTorch y pide algoritmos deterministas."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(True, warn_only=True)
    torch.backends.cudnn.benchmark = False


def versions() -> dict[str, str]:
    import platform
    return {
        "python": platform.python_version(),
        "torch": torch.__version__,
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "cuda": torch.version.cuda or "cpu",
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
    }


def save_json(obj: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding="utf-8")


def load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


# ---------------------------------------------------------------- datos


@dataclass
class Datos:
    """Usuarios y episodios de un tipo de logs. Validación y test no dependen de los logs."""

    dataset: str
    logs: str
    n_items: int
    train_users: list[User]
    val_users: list[User]
    test_users: list[User]
    train_eps: Episodes
    val_eps: Episodes
    train_epsilons: np.ndarray

    def logged_train_users(self) -> list[User]:
        """Episodios de train como usuarios, para ajustar las líneas base con los mismos logs."""
        e = self.train_eps
        return [User(int(e.user_ids[i]), int(e.groups[i]), e.items[i], e.ratings[i])
                for i in range(len(e.groups))]


def cargar_datos(logs: str = "random", dataset: str = "goodreads") -> Datos:
    """Particiones del protocolo y episodios de 20 pasos con los logs pedidos.

    Con logs `random` los episodios son tramos consecutivos de cada usuario
    (`make_episodes`). Con `mixto` los genera `protocolo.logs` (y los guarda en
    `outputs/logs`), con las mismas semillas que usa `protocolo.evaluar`.
    """
    n_items = num_items(dataset)
    train, val = split_by_user(load_train(dataset))
    test = load_test(dataset)

    def cache(split: str) -> Path | None:
        rel = logs_cache(dataset, logs, split)
        return None if rel is None else TP_DIR / rel

    tr = logged_episodes(logs, train, train, n_items, HORIZON, seed=0, cache=cache("train"))
    va = logged_episodes(logs, val, train, n_items, HORIZON, seed=1, cache=cache("val"))
    for ep in (tr.episodes, va.episodes):
        repeats = (np.sort(ep.items, axis=1)[:, 1:] == np.sort(ep.items, axis=1)[:, :-1]).any()
        assert not repeats, "Hay ítems repetidos dentro de un episodio"
    return Datos(dataset, logs, n_items, train, val, test, tr.episodes, va.episodes, tr.epsilons)


def episodes_to_tensors(ep: Episodes, device: torch.device) -> dict[str, torch.Tensor]:
    return {
        "items": torch.as_tensor(ep.items, dtype=torch.long, device=device),
        "ratings": torch.as_tensor(ep.ratings, dtype=torch.float32, device=device),
        "groups": torch.as_tensor(ep.groups, dtype=torch.long, device=device),
    }


def hide_groups(groups: torch.Tensor, frac: float, generator: torch.Generator) -> torch.Tensor:
    """Reemplaza el grupo por «desconocido» en una fracción `frac` de los episodios."""
    if frac <= 0:
        return groups
    hide = torch.rand(groups.shape[0], generator=generator) < frac
    return torch.where(hide.to(groups.device), torch.full_like(groups, UNKNOWN_GROUP), groups)


def seen_before_mask(items: torch.Tensor, n_items: int) -> torch.Tensor:
    """(B, T, n_items): True si el ítem ya se mostró antes del paso t del episodio.

    One-hot de los ítems, suma acumulada en T y desplazamiento de un paso, para
    que el ítem del paso t sólo quede enmascarado desde t + 1.
    """
    onehot = torch.nn.functional.one_hot(items, n_items).to(torch.int32)
    seen_up_to_t = onehot.cumsum(dim=1)
    seen_before = torch.zeros_like(seen_up_to_t)
    seen_before[:, 1:] = seen_up_to_t[:, :-1]
    return seen_before > 0


# ---------------------------------------------------------------- evaluación


class BatchPolicy(Protocol):
    """Política que puntúa muchas sesiones a la vez.

    `groups` tiene -1 cuando el grupo está oculto. Todas las sesiones de un
    llamado tienen el mismo largo de historial t: `items_seen` y
    `ratings_seen` son (B, t). Devuelve (B, n_items).
    """

    def batch_scores(self, groups: np.ndarray, items_seen: np.ndarray,
                     ratings_seen: np.ndarray) -> np.ndarray: ...


class SingleSessionAdapter:
    """Expone una `BatchPolicy` con la interfaz `Policy` del protocolo (una sesión a la vez)."""

    def __init__(self, policy: BatchPolicy):
        self.policy = policy
        self.group = -1

    def reset(self, group: int | None, horizon: int) -> None:
        self.group = -1 if group is None else int(group)

    def scores(self, items_seen: np.ndarray, ratings_seen: np.ndarray) -> np.ndarray:
        return self.policy.batch_scores(np.array([self.group]), items_seen[None, :], ratings_seen[None, :])[0]


def evaluate_batched(policy: BatchPolicy, users: list[User], n_items: int, config: SessionConfig,
                     seeds: Iterable[int] = EVAL_SEEDS, chunk: int = 4096) -> pd.DataFrame:
    """Mismo resultado que `protocolo.evaluar.evaluate`, con las sesiones en paralelo."""
    sessions, rngs, meta = [], [], []
    for seed in seeds:
        for index, user in enumerate(users):
            rng = np.random.default_rng([seed, index])  # igual que run_session
            session = Session(user, n_items, config, rng)
            bounds = session_bounds(session._available_hidden_ratings(), config.controlled_steps)
            sessions.append(session)
            rngs.append(rng)
            meta.append((user, seed, *bounds))
    n = len(sessions)
    groups = np.array([-1 if s.visible_group is None else s.visible_group for s in sessions])
    first_ranking: list[dict[str, float]] = [{} for _ in range(n)]

    for step in range(config.controlled_steps):
        items = np.array([s.items for s in sessions], dtype=np.int64).reshape(n, -1)
        ratings = np.array([s.ratings for s in sessions], dtype=np.float64).reshape(n, -1)
        scores = np.concatenate([
            np.asarray(policy.batch_scores(groups[i:i + chunk], items[i:i + chunk], ratings[i:i + chunk]),
                       dtype=np.float64)
            for i in range(0, n, chunk)
        ])
        for k, session in enumerate(sessions):
            mask = session.available_mask()
            if step == 0:
                first_ranking[k] = ranking_metrics(scores[k], session._hidden_ratings(), mask, k=10)
            session.step(choose(scores[k], mask, rngs[k]))

    rows = []
    steps = config.controlled_steps
    for k, session in enumerate(sessions):
        user, seed, random_expected, oracle = meta[k]
        controlled = np.array(session.ratings[config.warmup:])
        ret = float(np.sum(controlled))
        rows.append({
            "user_id": user.user_id,
            "group": user.group,
            "seed": seed,
            "return": ret,
            "full_return": float(np.sum(session.ratings)),
            "mean_rating": ret / steps,
            "hit_rate": float(np.mean(controlled >= RELEVANCE_THRESHOLD)),
            "normalized": normalized_score(ret, random_expected, oracle),
            "random_expected": random_expected,
            "oracle": oracle,
            **first_ranking[k],
        })
    return pd.DataFrame(rows)


def evaluate_conditions(policies: dict[str, BatchPolicy], users: list[User], n_items: int,
                        conditions: Iterable[tuple[int, bool]] = CONDITIONS,
                        seeds: Iterable[int] = EVAL_SEEDS) -> pd.DataFrame:
    """Evalúa varias políticas en varias condiciones. Una fila por sesión."""
    frames = []
    for name, policy in policies.items():
        for warmup, visible in conditions:
            cfg = SessionConfig(horizon=HORIZON, warmup=warmup, group_visible=visible)
            df = evaluate_batched(policy, users, n_items, cfg, seeds)
            frames.append(df.assign(policy=name, warmup=warmup, group_visible=visible))
    return pd.concat(frames, ignore_index=True)


def cached_eval(path: Path, make: Callable[[], pd.DataFrame], force: bool = False) -> pd.DataFrame:
    """Lee un CSV de resultados si existe; si no, lo calcula y lo guarda."""
    if path.exists() and not force:
        return pd.read_csv(path)
    df = make()
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    return df


# ---------------------------------------------------------------- resúmenes

COND_KEYS = ["policy", "warmup", "group_visible"]


def seed_summary(results: pd.DataFrame, metric: str = "normalized",
                 keys: list[str] = COND_KEYS) -> pd.DataFrame:
    """Media y desvío entre semillas de entrenamiento, separados del IC 95 % por usuario.

    `results` tiene una columna `train_seed`. Para cada semilla se calcula con
    `summarize` la media por usuario y su IC 95 %. Después se informa la media
    de esas medias, su desvío entre semillas y el IC 95 % medio.
    """
    per_seed = []
    for seed, df in results.groupby("train_seed"):
        s = summarize(df, by=keys)[metric]
        per_seed.append(s.assign(train_seed=seed))
    per_seed = pd.concat(per_seed).reset_index()
    out = per_seed.groupby(keys).agg(
        media=("mean", "mean"),
        desvio_semillas=("mean", "std"),
        ic95_usuarios=("ci95", "mean"),
        n_semillas=("train_seed", "nunique"),
    )
    return out


def baseline_summary(results: pd.DataFrame, metric: str = "normalized",
                     keys: list[str] = COND_KEYS) -> pd.DataFrame:
    """Lo mismo para políticas sin entrenamiento por gradiente (una sola «semilla»)."""
    s = summarize(results, by=keys)[metric]
    return pd.DataFrame({"media": s["mean"], "desvio_semillas": np.nan,
                         "ic95_usuarios": s["ci95"], "n_semillas": 0})


def read_protocol_sessions(path: Path) -> pd.DataFrame:
    """Lee un `sesiones.csv` de `protocolo.evaluar` con los tipos que usa `summarize`."""
    df = pd.read_csv(path)
    df["group_visible"] = df["group_visible"].astype(bool)
    return df
