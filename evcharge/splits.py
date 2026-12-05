"""Date-based train / validation / test split of the replayed Caltech sessions (Summer 2019).

Splitting by contiguous months (not by random days) keeps any within-month correlation, such
as the same regular drivers, the same weather and the same prices, from leaking from training
into evaluation.

  train       2019-05-01 .. 2019-06-30   (61 days)  PPO training; baseline sanity runs
  val         2019-07-01 .. 2019-07-31   (31 days)  PPO checkpoint selection; MPC margin tuning
  test        2019-08-01 .. 2019-08-31   (31 days)  final comparison, touched once

Fall 2019 hold-out (added after the August test results were seen, to get more evaluation days
for policies that were already frozen; nothing is trained or tuned on it):

  holdout     2019-09-01 .. 2019-12-04   (92 days)  Fall 2019, period "Fall 2019"
              excluding 2019-11-02 .. 11-04: their price episodes need 2026-11-01, the DST
              fall-back day (25 h), which CAISOPrice skips. Dec 5 onward has no prices yet
              (prices were downloaded on 2026-12-04).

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


HOLDOUT_PERIOD = 'Fall 2019'
HOLDOUT_START = date(2019, 9, 1)  # period start of "Fall 2019": seed s replays HOLDOUT_START + s
HOLDOUT_RANGE = (date(2019, 9, 1), date(2019, 12, 4))
HOLDOUT_EXCLUDE = (date(2019, 11, 2), date(2019, 11, 3), date(2019, 11, 4))
HOLDOUT_PRICE_FILE = 'data/caiso/caiso_DLAP_SCE-APND_2026-08-28_2026-12-04.csv'


def holdout_seeds() -> list[int]:
    from datetime import timedelta
    start, end = HOLDOUT_RANGE
    days = [start + timedelta(days=i) for i in range((end - start).days + 1)]
    return [(d - HOLDOUT_START).days for d in days if d not in HOLDOUT_EXCLUDE]


def split_seeds(name: str) -> list[int]:
    if name == 'holdout':
        return holdout_seeds()
    start, end = SPLITS[name]
    return list(range((start - PERIOD_START).days, (end - PERIOD_START).days + 1))


def split_period(name: str) -> str:
    return HOLDOUT_PERIOD if name == 'holdout' else PERIOD


def seed_to_date(seed: int) -> date:
    from datetime import timedelta
    return PERIOD_START + timedelta(days=seed)


def split_of_seed(seed: int) -> str:
    d = seed_to_date(seed)
    for name, (s, e) in SPLITS.items():
        if s <= d <= e:
            return name
    raise ValueError(f'seed {seed} ({d}) is outside every split')
