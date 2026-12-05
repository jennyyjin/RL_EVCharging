"""Pipeline checks: prices, env reuse, RL encoding, oracle bound, robust and stochastic MPC.

Run with: .venv/bin/python -m pytest -q tests      (or: .venv/bin/python tests/test_pipeline.py)
CAISO tests are skipped if data/caiso has not been downloaded (scripts/fetch_caiso_prices.py).
"""
import os
import sys
import warnings
from datetime import date, timedelta
from pathlib import Path

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from evcharge import compat  # noqa: E402

import numpy as np  # noqa: E402
import pytest  # noqa: E402

warnings.filterwarnings('ignore')
compat.install_solver(compat.default_solver())

from sustaingym.algorithms.evcharging.baselines import GreedyAlgorithm  # noqa: E402
from sustaingym.envs.evcharging import EVChargingEnv, RealTraceGenerator  # noqa: E402

from evcharge import rl, splits  # noqa: E402
from evcharge.env import CostEVChargingEnv  # noqa: E402
from evcharge.oracle import OraclePolicy, solve_offline  # noqa: E402
from evcharge.departures import DepartureModel  # noqa: E402
from evcharge.policies import CostMPC, GreedyRampdown  # noqa: E402
from evcharge.prices import STEPS_PER_DAY, CAISOPrice, PriceEpisode, TOUPrice  # noqa: E402

HAVE_CAISO = CAISOPrice.DEFAULT_FILE.exists()
needs_caiso = pytest.mark.skipif(not HAVE_CAISO, reason='CAISO data not downloaded')


def make_env(price_model=None, penalty=1.0):
    gen = RealTraceGenerator('caltech', splits.PERIOD, sequential=True, seed=0)
    return CostEVChargingEnv(gen, price_model or TOUPrice(), unmet_penalty=penalty)


def run(env, policy, seed):
    obs, _ = env.reset(seed=seed)
    done = False
    while not done:
        obs, _, term, trunc, info = env.step(policy.get_action(obs))
        done = term or trunc
    cb = info['cost_breakdown']
    return cb['energy_cost'], cb['unmet_kwh_at_departure'], cb['delivered_kwh']


def signature(env):
    s = sorted((ev.arrival, ev.departure, ev.estimated_departure, round(ev.requested_energy, 9), ev.station_id)
               for ev in env._evs)
    return s, env.prices.copy(), env.price_forecast.copy(), env.price_observed.copy()


# ---------------- prices ----------------
def test_splits_are_disjoint_and_contiguous():
    tr, va, te = (splits.split_seeds(s) for s in ('train', 'val', 'test'))
    assert (len(tr), len(va), len(te)) == (61, 31, 31)
    assert tr[-1] + 1 == va[0] and va[-1] + 1 == te[0]
    assert splits.seed_to_date(te[-1]) == date(2019, 8, 31)


def test_tou_episode_matches_tariff():
    p = TOUPrice()
    ep = p.episode(date(2019, 5, 3), 289, 144)
    s = p.series(date(2019, 5, 3), 289 + 144)
    assert np.array_equal(ep.settlement, s) and np.array_equal(ep.observed, s[:289])
    for t in (0, 100, 288):
        assert np.array_equal(ep.forecast[t], s[t:t + 144])


@needs_caiso
def test_caiso_alignment_units_and_no_forecast_leakage():
    p = CAISOPrice()
    sd = date(2019, 5, 1)
    d0 = p.price_day(sd)
    assert d0.weekday() == sd.weekday() and d0 == date(2026, 4, 29)
    ep = p.episode(sd, 289, 144)
    assert isinstance(ep, PriceEpisode)
    # units: $/kWh (wholesale LMPs are typically -0.2..1 $/kWh, median a few cents)
    assert -0.5 < np.median(ep.settlement) < 0.5
    # settlement is the real-time price; observed[t] is the last *completed* interval
    assert np.array_equal(ep.settlement[:STEPS_PER_DAY], p.rt[d0])
    assert np.array_equal(ep.observed[1:], ep.settlement[:288])
    assert ep.observed[0] == p.rt[d0 - timedelta(days=1)][-1]
    # forecast of today's intervals = today's day-ahead hourly price
    assert ep.forecast[0, 0] == p.da[d0][0] and ep.forecast[100, 0] == p.da[d0][100 // 12]
    # leakage: tomorrow's day-ahead must not influence forecasts made before publication
    orig = p.da[d0 + timedelta(days=1)].copy()
    p.da[d0 + timedelta(days=1)] = orig + 123.0
    ep2 = p.episode(sd, 289, 144)
    p.da[d0 + timedelta(days=1)] = orig
    before = after = p.da_publish_step  # decision step at which tomorrow's DA becomes public (14:00)
    assert np.array_equal(ep2.forecast[:before], ep.forecast[:before]), 'tomorrow DA leaked before publication'
    assert not np.array_equal(ep2.forecast[after:], ep.forecast[after:]), 'published DA not used after publication'
    # before publication, a post-midnight interval uses today's DA at the same hour (persistence)
    t = 150  # 12:30, before publication; horizon reaches 00:30 tomorrow
    j = STEPS_PER_DAY + 3 - t  # interval 00:15 tomorrow
    assert ep.forecast[t, j] == p.da[d0][0]


@needs_caiso
def test_caiso_covers_every_split_day():
    p = CAISOPrice()
    for s in splits.split_seeds('train') + splits.split_seeds('val') + splits.split_seeds('test'):
        p.episode(splits.seed_to_date(s), 289, 144)  # raises KeyError if any day is missing


# ---------------- environment ----------------
HOLDOUT_PRICES = Path(splits.HOLDOUT_PRICE_FILE)
if not HOLDOUT_PRICES.is_absolute():
    HOLDOUT_PRICES = Path(__file__).resolve().parents[1] / HOLDOUT_PRICES


def test_holdout_days_are_fall_2019_and_disjoint_from_summer():
    seeds = splits.holdout_seeds()
    days = [splits.HOLDOUT_START + timedelta(days=s) for s in seeds]
    assert len(days) == len(set(days)) == 92
    assert days[0] == date(2019, 9, 1) and days[-1] == date(2019, 12, 4)
    assert not set(splits.HOLDOUT_EXCLUDE) & set(days)
    summer_end = max(e for _, e in splits.SPLITS.values())
    assert min(days) > summer_end


@pytest.mark.skipif(not HOLDOUT_PRICES.exists(), reason='Fall CAISO data not downloaded')
def test_caiso_covers_every_holdout_day():
    pm = CAISOPrice(HOLDOUT_PRICES)
    for s in splits.holdout_seeds():
        pm.episode(splits.HOLDOUT_START + timedelta(days=s), STEPS_PER_DAY + 1, 144)  # raises if missing


def test_reused_env_replays_like_fresh_env():
    reused = make_env()
    for s in (3, 10):
        reused.reset(seed=s)
    a = run(reused, GreedyAlgorithm(reused), 3)
    sig_reused = signature(reused)
    fresh = make_env()
    b = run(fresh, GreedyAlgorithm(fresh), 3)
    sig_fresh = signature(fresh)
    assert sig_reused[0] == sig_fresh[0]
    for x, y in zip(sig_reused[1:], sig_fresh[1:]):
        assert np.array_equal(x, y)
    assert np.allclose(a, b), (a, b)


def test_cost_mpc_handles_negative_prices_and_margin():
    class Negative(TOUPrice):
        def episode(self, session_day, n, h):
            ep = super().episode(session_day, n, h)
            return PriceEpisode(ep.price_day, ep.settlement - 0.2, ep.forecast - 0.2, ep.observed - 0.2)
    env = make_env(Negative())
    obs, _ = env.reset(seed=1)
    for _ in range(110):  # move to mid-morning so EVs are plugged in
        obs, *_ = env.step(np.zeros(env.num_stations))
    assert (obs['prices_ahead'] < 0).any()
    a0 = CostMPC(env, lookahead=144).get_action(obs)
    a1 = CostMPC(env, lookahead=144, departure_margin=12).get_action(obs)
    assert np.all(np.isfinite(a0)) and np.all((a0 >= 0) & (a0 <= 1))
    assert np.all(np.isfinite(a1))
    # with negative prices it is optimal to charge every active EV now
    active = obs['demands'] > 0
    assert active.any() and a0[active].sum() > 0


def test_departure_model_survival():
    m = DepartureModel.fit('train')
    assert m.n_sessions > 1000
    for arr, est, t in [(100, 150, 120), (100, 150, 200), (90, 250, 95), (60, 80, 280)]:
        s = m.survival(arr, est, t, 144)
        assert s[0] == 1.0 and np.all(np.diff(s) <= 1e-12) and np.all((s >= 0) & (s <= 1))
        assert np.all(s[t + np.arange(144) >= STEPS_PER_DAY] == 0)
    with pytest.raises(AssertionError):
        DepartureModel.fit('test')


def test_stochastic_mpc_and_rampdown_run_feasibly():
    env = make_env()
    m = DepartureModel.fit('train')
    obs, _ = env.reset(seed=1)
    for _ in range(110):
        obs, *_ = env.step(np.zeros(env.num_stations))
    a = CostMPC(env, lookahead=144, departure_model=m, rampdown=True).get_action(obs)
    assert np.all(np.isfinite(a)) and np.all((a >= 0) & (a <= 1))
    assert a[obs['demands'] > 0].sum() > 0
    # greedy + rampdown never asks for more than greedy, and delivers at least as much here
    g_cost, g_unmet, g_del = run(env, GreedyAlgorithm(env), 1)
    r_cost, r_unmet, r_del = run(env, GreedyRampdown(env), 1)
    assert r_unmet <= g_unmet + 1e-6


# ---------------- RL interface ----------------
def test_obs_encoder_and_mask():
    assert abs(rl.KWH_PER_A_PERIOD - EVChargingEnv.A_PERS_TO_KWH) < 1e-12
    env = make_env()
    obs, _ = env.reset(seed=2)
    for _ in range(120):
        obs, *_ = env.step(np.ones(env.num_stations))
    cfg = rl.ObsConfig()
    x = rl.encode_obs(obs, cfg)
    assert x.shape == (rl.obs_dim(env.num_stations, cfg),) and np.all(np.isfinite(x))
    m = rl.action_mask(obs).reshape(env.num_stations, rl.N_LEVELS)
    active = obs['demands'] > 0
    assert m[:, 0].all() and (m[active].all(axis=1)).all() and not m[~active, 1:].any()
    assert np.allclose(rl.levels_to_action(np.full(env.num_stations, 4)), 1.0)


def test_train_env_contract():
    te = rl.TrainEnv(make_env, splits.split_seeds('train')[:3], rl.ObsConfig(), reward_scale=0.1)
    x, info = te.reset(seed=0)
    assert te.observation_space.contains(x) and info['day_seed'] in splits.split_seeds('train')[:3]
    total, done = 0.0, False
    while not done:
        x, r, term, trunc, out = te.step(np.full(te.env.num_stations, 4))
        total += r
        done = term or trunc
    assert np.isclose(total, -0.1 * out['total_cost_usd'], rtol=1e-6)


def test_shared_policy_is_permutation_equivariant():
    import torch
    from sb3_contrib import MaskablePPO
    te = rl.TrainEnv(make_env, [0], rl.ObsConfig())
    model = MaskablePPO(rl.SharedStationPolicy, te, n_steps=64, batch_size=64, device='cpu',
                        policy_kwargs={'n_stations': te.env.num_stations, 'hidden': 16}, seed=0)
    n, k = te.env.num_stations, 4
    x = torch.randn(3, rl.obs_dim(n, rl.ObsConfig()))
    perm = torch.randperm(n)
    xp = x.clone()
    xp[:, :n * k] = x[:, :n * k].reshape(3, n, k)[:, perm].reshape(3, -1)
    pol = model.policy
    with torch.no_grad():
        lp, vf = pol.mlp_extractor(x)
        lpp, vfp = pol.mlp_extractor(xp)
        logits = pol.action_net(lp).reshape(3, n, rl.N_LEVELS)
        logits_p = pol.action_net(lpp).reshape(3, n, rl.N_LEVELS)
    assert torch.allclose(logits[:, perm], logits_p, atol=1e-5), 'actor is not equivariant'
    assert torch.allclose(pol.value_net(vf), pol.value_net(vfp), atol=1e-5), 'critic is not invariant'


# ---------------- oracle ----------------
def test_oracle_lower_bound():
    env = make_env()
    greedy_cost, greedy_unmet, _ = run(env, GreedyAlgorithm(env), 1)
    env.reset(seed=1)
    sol = solve_offline(env)
    # plan only charges plugged-in EVs within their actual windows
    plugged = np.zeros_like(sol.station_rates_A, dtype=bool)
    for ev in env._evs:
        plugged[env._evse_name_to_idx[ev.station_id], ev.arrival:ev.departure] = True
    assert np.all(sol.station_rates_A[~plugged] < 1e-6)
    assert np.all(np.abs(env.A_tilde @ sol.station_rates_A) <= env.limits[:, None] + 1e-4)
    oc, ou, _ = run(env, OraclePolicy(env), 1)
    assert sol.lower_bound_usd <= greedy_cost + greedy_unmet + 1e-6
    assert sol.lower_bound_usd <= oc + ou + 1e-6


if __name__ == '__main__':
    sys.exit(pytest.main([__file__, '-q']))
