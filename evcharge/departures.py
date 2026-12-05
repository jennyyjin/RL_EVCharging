"""Empirical model of when drivers actually leave, fitted on the training days only.

Drivers' own departure estimates are poor. On the training days (May-June 2019) the actual
stay correlates only 0.32 with the estimated stay. The median driver leaves about 50 min
*after* the estimate, but 10% leave more than 2.5 h early. A policy that treats the estimate
as exact either defers charging it never gets to do (CostMPC) or gives up price savings.

The model is the empirical distribution of the error  err = actual - estimated departure
(5-min periods), conditioned on the estimated stay (estimated departure - arrival). Short
and long estimated stays behave differently (short ones are mostly late, long ones are more
often early). Stays are split into `n_bins` quantile bins of the training sessions.

survival(arrival, est_departure, t, L) returns, for an EV still plugged in at interval t,
    S[tau] = P(departure > t + tau | departure > t),   tau = 0..L-1,
i.e. the probability that the EV is still there to be charged in interval t + tau
(an EV is plugged in for intervals arrival <= k < departure). S[0] = 1. When fewer than
`min_samples` training sessions in the bin outlast t (the EV has already stayed unusually
long), the bins are pooled; if that is still too few, the remaining stay is taken to be
geometric with mean `fallback_mean` periods.

Sessions are built with SustainGym's own RealTraceGenerator filtering (claimed sessions,
same-day departures, Caltech stations), so the training data match what the env replays.
"""
from __future__ import annotations

from functools import lru_cache

import numpy as np

from evcharge import splits


def training_sessions(split: str = 'train') -> np.ndarray:
    """(arrival, departure, estimated_departure) in periods for every session of a split."""
    from sustaingym.envs.evcharging import RealTraceGenerator
    gen = RealTraceGenerator('caltech', splits.PERIOD, sequential=True, seed=0)
    rows = []
    for seed in splits.split_seeds(split):
        gen.set_seed(seed)  # selects the session day, exactly as env.reset(seed) does
        df = gen._create_events()
        if len(df):
            rows.append(df[['arrival', 'departure', 'estimated_departure']].to_numpy(dtype=float))
    return np.concatenate(rows)


class DepartureModel:
    def __init__(self, sessions: np.ndarray, n_bins: int = 5, min_samples: int = 30,
                 fallback_mean: float = 12.0, horizon_end: int = 288):
        arr, dep, est = sessions.T
        self.est_stay = est - arr
        self.err = dep - est
        self.edges = np.quantile(self.est_stay, np.linspace(0, 1, n_bins + 1)[1:-1])
        self.bin_of = np.searchsorted(self.edges, self.est_stay, side='right')
        self.n_bins, self.min_samples = n_bins, min_samples
        self.fallback_mean, self.horizon_end = fallback_mean, horizon_end
        self.n_sessions = len(sessions)

    @classmethod
    @lru_cache(maxsize=4)
    def fit(cls, split: str = 'train', n_bins: int = 5) -> 'DepartureModel':
        assert split != 'test', 'never fit on the test days'
        return cls(training_sessions(split), n_bins=n_bins)

    def survival(self, arrival: float, est_departure: float, t: int, L: int) -> np.ndarray:
        """P(still plugged in during interval t+tau | plugged in at t), tau = 0..L-1."""
        b = int(np.searchsorted(self.edges, est_departure - arrival, side='right'))
        dep = est_departure + self.err[self.bin_of == b]  # departure samples for this EV
        dep = dep[dep > t]
        if len(dep) < self.min_samples:
            dep = est_departure + self.err
            dep = dep[dep > t]
        k = t + np.arange(L)
        if len(dep) < self.min_samples:
            s = np.exp(-np.arange(L) / self.fallback_mean)
        else:
            dep = np.sort(dep)
            # fraction of samples with departure > k
            s = 1.0 - np.searchsorted(dep, k, side='right') / len(dep)
        s[k >= self.horizon_end] = 0.0
        return s
