"""Electricity price models. Every series is in $/kWh, one value per 5-minute step.

Index k of a series is the price of the interval [k*5 min, (k+1)*5 min) after local
midnight (America/Los_Angeles) of the episode day. Series may extend past 288 steps,
continuing into the next day, so that forecasts near midnight are well defined.

TOUPrice is a stand-in: a fixed, published retail time-of-use tariff, NOT CAISO
market data. Because a tariff is published in advance, giving policies its future
values is not leakage. A CAISO-based model will replace it for final results.
"""
from __future__ import annotations

from datetime import date, timedelta

import numpy as np

STEP_MIN = 5
STEPS_PER_DAY = 24 * 60 // STEP_MIN


class TOUPrice:
    """SCE TOU EV-4 summer energy rates, as listed in Lee et al. (2021), Table III.

    Weekdays: off-peak 23:00-08:00 $0.056; mid-peak 08:00-12:00 and 18:00-23:00
    $0.092; peak 12:00-18:00 $0.267. Weekends: $0.056 all day.
    Simplifications (documented): summer rates are used for every date; holidays are
    treated as ordinary weekdays; the demand charge is omitted (team decision).
    """
    name = 'sce_tou_ev4_summer'
    is_market_data = False
    OFF, MID, PEAK = 0.056, 0.092, 0.267

    def _day(self, d: date) -> np.ndarray:
        p = np.full(STEPS_PER_DAY, self.OFF)
        if d.weekday() < 5:
            h = np.arange(STEPS_PER_DAY) * STEP_MIN / 60
            p[(h >= 8) & (h < 12)] = self.MID
            p[(h >= 18) & (h < 23)] = self.MID
            p[(h >= 12) & (h < 18)] = self.PEAK
        return p

    def series(self, day: date, n_steps: int) -> np.ndarray:
        n_days = -(-n_steps // STEPS_PER_DAY)
        full = np.concatenate([self._day(day + timedelta(days=i)) for i in range(n_days)])
        return full[:n_steps]


PRICE_MODELS = {'tou': TOUPrice}
