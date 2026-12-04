"""Date-based train / validation / test split of the replayed Caltech sessions (Summer 2019).

Splitting by contiguous months (not by random days) keeps any within-month correlation, such
as the same regular drivers, the same weather and the same prices, from leaking from training
into evaluation.

  train       2019-05-01 .. 2019-06-30   (61 days)  PPO training; baseline sanity runs
  val         2019-07-01 .. 2019-07-31   (31 days)  PPO checkpoint selection; MPC margin tuning
  test        2019-08-01 .. 2019-08-31   (31 days)  final comparison, touched once

With RealTraceGenerator(site, 'Summer 2019', sequential=True), seed s replays day
2019-05-01 + s, so each split is a contiguous range of seeds.
"""
from __future__ import annotations

from datetime import date

PERIOD = 'Summer 2019'
PERIOD_START = date(2019, 5, 1)
SPLITS = {
    'train': (date(2019, 5, 1), date(2019, 6, 30)),
    'val': (date(2019, 7, 1), date(2019, 7, 31)),
    'test': (date(2019, 8, 1), date(2019, 8, 31)),
}


def split_seeds(name: str) -> list[int]:
    start, end = SPLITS[name]
    return list(range((start - PERIOD_START).days, (end - PERIOD_START).days + 1))


def seed_to_date(seed: int) -> date:
    from datetime import timedelta
    return PERIOD_START + timedelta(days=seed)


def split_of_seed(seed: int) -> str:
    d = seed_to_date(seed)
    for name, (s, e) in SPLITS.items():
        if s <= d <= e:
            return name
    raise ValueError(f'seed {seed} ({d}) is outside every split')
