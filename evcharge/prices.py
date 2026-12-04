"""Electricity price models. All prices are in $/kWh, one value per 5-minute interval.

Interval k of an episode is [k*5 min, (k+1)*5 min) after local midnight (America/Los_Angeles)
of the episode's price day. Arrays extend past 288 intervals, into the next day, so that
forecasts near midnight are well defined.

Every model returns a PriceEpisode with three arrays, which keep "what is paid" separate from
"what the operator could know when deciding":

  settlement[k]   price actually charged for energy delivered in interval k (used in the reward)
  forecast[t, j]  forecast, made at decision step t, of the price of interval t + j
  observed[t]     latest price signal known at decision step t

For a published tariff (TOUPrice) all three are the tariff itself: it is known in advance, so
giving it to policies is not leakage. For market prices (CAISOPrice) they differ; see that class.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path

import numpy as np

STEP_MIN = 5
STEPS_PER_DAY = 24 * 60 // STEP_MIN
STEPS_PER_HOUR = 60 // STEP_MIN
REPO_ROOT = Path(__file__).resolve().parents[1]


@dataclass(frozen=True)
class PriceEpisode:
    price_day: date            # calendar day the prices come from
    settlement: np.ndarray     # (n_decisions + horizon,)
    forecast: np.ndarray       # (n_decisions, horizon)
    observed: np.ndarray       # (n_decisions,)

    def __post_init__(self):
        n, h = self.forecast.shape
        assert self.settlement.shape == (n + h,) and self.observed.shape == (n,)
        for a in (self.settlement, self.forecast, self.observed):
            assert np.all(np.isfinite(a)), 'price arrays must be finite'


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

    def episode(self, session_day: date, n_decisions: int, horizon: int) -> PriceEpisode:
        s = self.series(session_day, n_decisions + horizon)
        fc = np.lib.stride_tricks.sliding_window_view(s, horizon)[:n_decisions].copy()
        return PriceEpisode(session_day, s, fc, s[:n_decisions].copy())


class CAISOPrice:
    """CAISO wholesale LMPs at one node: real-time settlement, day-ahead forecast.

    Data: scripts/fetch_caiso_prices.py output (OASIS PRC_LMP DAM hourly, PRC_INTVL_LMP RTM
    5-minute), converted from $/MWh to $/kWh. Negative prices are kept as they are: the
    operator is paid to consume.

    settlement  real-time 5-minute LMP of the interval.
    observed    real-time LMP of the most recent *completed* interval (t - 1). The real-time
                price of the current interval is only known after it ends.
    forecast    day-ahead hourly LMP of the hour containing each future interval, if that
                day-ahead result had been published by decision time. CAISO publishes day D's
                day-ahead results at about 13:00 on day D-1, sometimes later. We conservatively
                treat them as available from 14:00 (`da_publish_hour`). For hours whose
                day-ahead price is not yet published (after midnight, when deciding before
                13:00), the forecast uses the latest published day's price at the same hour
                of day (persistence).

    Day mapping. OASIS keeps only about 3 years online, so 2019 prices cannot be downloaded.
    Session day D (ACN-Data, 2019) uses prices from D + `day_offset_days`. The default,
    2555 days = 365 weeks, maps 2019-05-01..08-31 to 2026-04-29..08-29 and preserves the day
    of week (weekday/weekend price patterns stay aligned). Holidays are not aligned.
    """
    name = 'caiso_rtm_dam'
    is_market_data = True
    DEFAULT_FILE = REPO_ROOT / 'data/caiso/caiso_DLAP_SCE-APND_2026-04-28_2026-08-30.csv'

    def __init__(self, path: str | Path | None = None, day_offset_days: int = 2555,
                 da_publish_hour: int = 14):
        import pandas as pd

        assert day_offset_days % 7 == 0, 'offset must be whole weeks to preserve the weekday'
        self.path = Path(path) if path else self.DEFAULT_FILE
        if not self.path.exists():
            raise FileNotFoundError(
                f'{self.path} not found. Run scripts/fetch_caiso_prices.py first (see README).')
        self.day_offset = timedelta(days=day_offset_days)
        self.da_publish_step = da_publish_hour * STEPS_PER_HOUR
        df = pd.read_csv(self.path, parse_dates=['interval_start_local'])
        df['local'] = pd.to_datetime(df['interval_start_local'], utc=True).dt.tz_convert('America/Los_Angeles')
        df['day'] = df['local'].dt.date
        df['minute'] = df['local'].dt.hour * 60 + df['local'].dt.minute
        df['usd_per_kwh'] = df['price_usd_per_mwh'] / 1000.0
        self.rt = self._by_day(df[df.market == 'RTM'], STEP_MIN, STEPS_PER_DAY)
        self.da = self._by_day(df[df.market == 'DAM'], 60, 24)
        self.node = self.path.stem.split('_')[1] if self.path.stem.startswith('caiso_') else 'unknown'

    @staticmethod
    def _by_day(df, minutes_per_slot: int, n_slots: int) -> dict[date, np.ndarray]:
        """{local day: prices per slot}; only complete days (no DST days, no gaps) are kept."""
        out = {}
        for d, g in df.groupby('day'):
            if len(g) != n_slots or g['minute'].nunique() != n_slots:
                continue  # incomplete day; asking for it later raises a clear error
            arr = np.empty(n_slots)
            arr[(g['minute'].to_numpy() // minutes_per_slot)] = g['usd_per_kwh'].to_numpy()
            out[d] = arr
        return out

    def price_day(self, session_day: date) -> date:
        return session_day + self.day_offset

    def _get(self, table: dict, d: date, what: str) -> np.ndarray:
        if d not in table:
            raise KeyError(f'No complete CAISO {what} prices for {d} in {self.path.name}. '
                           'Download a wider date range with scripts/fetch_caiso_prices.py.')
        return table[d]

    def episode(self, session_day: date, n_decisions: int, horizon: int) -> PriceEpisode:
        d0 = self.price_day(session_day)
        n = n_decisions + horizon
        n_days = -(-n // STEPS_PER_DAY)
        rt = np.concatenate([self._get(self.rt, d0 + timedelta(days=i), 'real-time') for i in range(n_days)])
        settlement = rt[:n].copy()
        prev_last = self._get(self.rt, d0 - timedelta(days=1), 'real-time')[-1]
        observed = np.concatenate([[prev_last], rt[:n_decisions - 1]])

        # day-ahead, expanded to 5-minute slots, for every day the horizon can reach
        da = np.stack([np.repeat(self._get(self.da, d0 + timedelta(days=i), 'day-ahead'), STEPS_PER_HOUR)
                       for i in range(n_days)])  # (n_days, 288)
        forecast = np.empty((n_decisions, horizon))
        for t in range(n_decisions):
            k = t + np.arange(horizon)
            day, slot = k // STEPS_PER_DAY, k % STEPS_PER_DAY
            # day-ahead for relative day i is public from step i*288 - (24h - publish hour)
            published = day * STEPS_PER_DAY - (STEPS_PER_DAY - self.da_publish_step) <= t
            latest_known = (t + STEPS_PER_DAY - self.da_publish_step) // STEPS_PER_DAY
            src_day = np.where(published, day, np.minimum(day, latest_known))
            forecast[t] = da[src_day, slot]
        return PriceEpisode(d0, settlement, forecast, observed)


PRICE_MODELS = {'tou': TOUPrice, 'caiso': CAISOPrice}
