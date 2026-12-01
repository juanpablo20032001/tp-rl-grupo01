import numpy as np
import pandas as pd
import pytest
import torch

from grupo01.comun import SingleSessionAdapter, evaluate_batched, seen_before_mask
from grupo01.dt import DecisionTransformer, DTPolicy, dt_batch, policy_inputs
from grupo01.iql import IQL, IQLPolicy, expectile_loss, iql_losses
from protocolo.datos import User
from protocolo.evaluar import evaluate
from protocolo.simulador import SessionConfig

N_ITEMS = 40
T = 20


def random_batch(B=6, seed=0):
    g = torch.Generator().manual_seed(seed)
    items = torch.stack([torch.randperm(N_ITEMS, generator=g)[:T] for _ in range(B)])
    ratings = torch.randint(1, 6, (B, T), generator=g).float()
    groups = torch.randint(0, 9, (B,), generator=g)
    return items, ratings, groups


# ---------------------------------------------------------------- DT


def test_seen_before_mask_matches_guide_example():
    m = seen_before_mask(torch.tensor([[17, 302, 45]]), 400)[0]
    assert m[0].sum() == 0
    assert m[1].nonzero().flatten().tolist() == [17]
    assert m[2].nonzero().flatten().tolist() == [17, 302]


@pytest.mark.parametrize("t", [0, 7, 19])
def test_dt_prediction_at_t_ignores_current_and_future_tokens(t):
    torch.manual_seed(0)
    model = DecisionTransformer(N_ITEMS, T, d_model=32, n_layers=2, n_heads=2).eval()
    b = dt_batch(*random_batch())
    base = model(b["rtg"], b["items"], b["prev_ratings"], b["groups"])[:, t]
    items2 = b["items"].clone()
    items2[:, t:] = torch.randint(0, N_ITEMS, items2[:, t:].shape)  # a_t y lo que sigue
    rtg2 = b["rtg"].clone()
    rtg2[:, t + 1:] = 0.0                                             # R̂ futuros
    prev2 = b["prev_ratings"].clone()
    prev2[:, t + 1:] = 5.0                                            # estados futuros (incluyen r_t)
    out = model(rtg2, items2, prev2, b["groups"])[:, t]
    assert torch.allclose(base, out, atol=1e-5)


def test_dt_prediction_depends_on_past_tokens():
    torch.manual_seed(0)
    model = DecisionTransformer(N_ITEMS, T, d_model=32, n_layers=2, n_heads=2).eval()
    b = dt_batch(*random_batch())
    base = model(b["rtg"], b["items"], b["prev_ratings"], b["groups"])[:, 7]
    items2 = b["items"].clone()
    items2[:, 3] = (items2[:, 3] + 1) % N_ITEMS
    assert not torch.allclose(base, model(b["rtg"], items2, b["prev_ratings"], b["groups"])[:, 7])


def test_dt_policy_inputs_subtract_revealed_ratings():
    x = policy_inputs(np.array([3, -1]), np.array([[10, 11], [12, 13]]), np.array([[5.0, 4.0], [1.0, 2.0]]),
                      target=90.0, pad_item=N_ITEMS)
    assert x["rtg"].tolist() == [[90, 85, 81], [90, 89, 87]]
    assert x["items"][:, -1].tolist() == [N_ITEMS, N_ITEMS]
    assert x["prev_ratings"].tolist() == [[0, 5, 4], [0, 1, 2]]
    assert x["groups"].tolist() == [3, 8]


# ---------------------------------------------------------------- IQL


@pytest.mark.parametrize("tau,expected", [(0.5, 4.0), (0.7, 5.5), (0.9, 8.0), (0.99, 9.765)])
def test_expectile_of_guide_example(tau, expected):
    q = torch.tensor([1.0, 2.0, 3.0, 10.0])
    v = torch.zeros(1, requires_grad=True)
    opt = torch.optim.Adam([v], lr=0.05)
    for _ in range(3000):
        opt.zero_grad()
        expectile_loss(q - v, tau).backward()
        opt.step()
    assert v.item() == pytest.approx(expected, abs=0.02)


def test_iql_last_step_is_terminal():
    torch.manual_seed(0)
    model = IQL(N_ITEMS, d=16)
    with torch.no_grad():
        model.v.out.bias.fill_(100.0)  # V grande: si se bootstrapeara en el último paso, se notaría
        model.v.out.weight.zero_()
    items, ratings, groups = random_batch()
    out = iql_losses(model, items, ratings, groups, gamma=0.9, tau=0.7, beta=3.0)
    r = (ratings - 3) / 2
    assert torch.allclose(out["td_target"][:, -1], r[:, -1])
    assert torch.allclose(out["td_target"][:, :-1], r[:, :-1] + 90.0)


def test_iql_each_loss_reaches_only_its_network():
    torch.manual_seed(0)
    items, ratings, groups = random_batch()
    for name in ("v", "q", "pi"):
        model = IQL(N_ITEMS, d=16)
        iql_losses(model, items, ratings, groups, gamma=0.9, tau=0.7, beta=3.0)[name].backward()
        for other in ("v", "q", "pi", "q_target"):
            grads = [p.grad for p in getattr(model, other).parameters()]
            has_grad = any(g is not None and g.abs().sum() > 0 for g in grads)
            assert has_grad == (other == name), (name, other)


def test_awr_weights_are_clipped():
    torch.manual_seed(0)
    model = IQL(N_ITEMS, d=16)
    with torch.no_grad():
        model.q_target.out.bias.fill_(50.0)  # ventajas enormes
    out = iql_losses(model, *random_batch(), gamma=0.0, tau=0.7, beta=10.0, max_weight=100.0)
    assert out["weights"].max() <= 100.0


# ---------------------------------------------------------------- evaluación por lotes


class HistoryPolicy:
    """Política sintética cuyos puntajes dependen del grupo y del historial."""

    def __init__(self, seed=0):
        rng = np.random.default_rng(seed)
        self.base = rng.normal(size=(9, N_ITEMS))
        self.mix = rng.normal(size=(N_ITEMS, N_ITEMS))

    def batch_scores(self, groups, items_seen, ratings_seen):
        g = np.where(groups < 0, 8, groups)
        s = self.base[g].copy()
        for k in range(items_seen.shape[1]):
            s += 0.1 * (ratings_seen[:, k:k + 1] - 3) * self.mix[items_seen[:, k]]
        return s


@pytest.mark.parametrize("warmup,visible", [(0, True), (0, False), (5, True), (5, False)])
def test_batched_evaluation_matches_protocol(warmup, visible):
    rng = np.random.default_rng(1)
    users = [User(i, i % 8, rng.permutation(N_ITEMS)[: 25 + i % 10], rng.integers(1, 6, 40).astype(float)[: 25 + i % 10])
             for i in range(30)]
    cfg = SessionConfig(horizon=T, warmup=warmup, group_visible=visible)
    policy = HistoryPolicy()
    official = evaluate(SingleSessionAdapter(policy), users, N_ITEMS, cfg, seeds=(0, 1))
    batched = evaluate_batched(policy, users, N_ITEMS, cfg, seeds=(0, 1), chunk=7)
    pd.testing.assert_frame_equal(official, batched)


@pytest.mark.parametrize("make", [lambda: DTPolicy(DecisionTransformer(N_ITEMS, T, 32, 2, 2), 80.0),
                                  lambda: IQLPolicy(IQL(N_ITEMS, d=16), "pi"),
                                  lambda: IQLPolicy(IQL(N_ITEMS, d=16), "q")])
def test_model_policies_match_protocol(make):
    torch.manual_seed(0)
    policy = make()
    rng = np.random.default_rng(2)
    users = [User(i, i % 8, np.arange(N_ITEMS), rng.integers(1, 6, N_ITEMS).astype(float)) for i in range(12)]
    cfg = SessionConfig(horizon=T, warmup=5, group_visible=False)
    official = evaluate(SingleSessionAdapter(policy), users, N_ITEMS, cfg, seeds=(0,))
    batched = evaluate_batched(policy, users, N_ITEMS, cfg, seeds=(0,))
    pd.testing.assert_frame_equal(official, batched)
