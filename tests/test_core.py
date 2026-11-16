"""Basic checks for evcharge. Run with: .venv/bin/python tests/test_core.py"""
import os
import sys
import warnings
from datetime import date

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from evcharge import compat  # noqa: E402

import numpy as np  # noqa: E402

warnings.filterwarnings('ignore')
compat.install_solver('MOSEK' if 'MOSEK' in __import__('cvxpy').installed_solvers() else 'CLARABEL')

from sustaingym.envs.evcharging import RealTraceGenerator  # noqa: E402

from evcharge.env import CostEVChargingEnv  # noqa: E402
from evcharge.prices import TOUPrice  # noqa: E402


def test_tou():
    p = TOUPrice()
    wd = p.series(date(2019, 5, 1), 288)    # Wednesday
    we = p.series(date(2019, 5, 4), 288)    # Saturday
    at = lambda s, h, m=0: s[(h * 60 + m) // 5]  # noqa: E731
    assert at(wd, 3) == 0.056 and at(wd, 7, 55) == 0.056
    assert at(wd, 8) == 0.092 and at(wd, 11, 55) == 0.092
    assert at(wd, 12) == 0.267 and at(wd, 17, 55) == 0.267
    assert at(wd, 18) == 0.092 and at(wd, 22, 55) == 0.092 and at(wd, 23) == 0.056
    assert np.all(we == 0.056)
    long = p.series(date(2019, 5, 3), 288 + 144)  # Friday into Saturday
    assert np.all(long[288:] == 0.056) and len(long) == 432
    print('test_tou ok')


def test_feasible_rounding():
    env = CostEVChargingEnv(RealTraceGenerator('caltech', 'Summer 2019', sequential=True, seed=0), TOUPrice())
    env.reset(seed=0)
    rng = np.random.default_rng(0)
    for trial in range(300):
        # random targets, including clearly infeasible ones (all stations at high rates)
        target = rng.uniform(0, 32, env.num_stations) * (rng.random(env.num_stations) < rng.uniform(0.2, 1))
        if not env.feasible(target):
            target = target * min(1.0, 0.999 * np.min(env.limits / np.maximum(np.abs(env.A_tilde @ target), 1e-9)))
        r = env._round_feasible(target)
        assert env.feasible(r), 'rounded schedule violates a network constraint'
        for i in range(env.num_stations):
            assert r[i] in env.allowed[i], f'pilot {r[i]} not allowed at station {i}'
            ceil_i = env.allowed[i][env.allowed[i] >= target[i] - 1e-6].min()
            assert r[i] <= ceil_i + 1e-9, 'pilot exceeds smallest allowed value >= target'
            floor_i = env.allowed[i][env.allowed[i] <= target[i] + 1e-6].max()
            assert r[i] >= floor_i - 1e-9, 'pilot below its rounded-down value'
    print('test_feasible_rounding ok (300 random feasible targets)')


if __name__ == '__main__':
    test_tou()
    test_feasible_rounding()
