#!/usr/bin/env python
"""Download CAISO OASIS locational marginal prices (LMPs) for one node and save a tidy CSV.

Markets
  DAM  day-ahead market, hourly LMP      (OASIS report PRC_LMP, version 12)
  RTM  real-time market, 5-minute LMP    (OASIS report PRC_INTVL_LMP, version 3)

Output: <out>/caiso_<node>_<start>_<end>.csv with columns
  market, interval_start_utc, interval_start_local (America/Los_Angeles),
  operating_date (local), price_usd_per_mwh
plus a JSON sidecar recording the query, download time and completeness checks.

Why recent dates: OASIS keeps only about 3 years online. Queries for 2019 (the year of the
ACN-Data sessions) return "No data returned" (error 1000). evcharge/prices.py therefore maps
each 2019 session day to a 2026 price day with the same weekday (see CAISOPrice).

Etiquette: OASIS rate-limits clients. We wait --pause seconds between requests and retry with
backoff on errors. Raw zip responses are cached in <out>/raw/, so reruns do not re-download.

Example:
    python scripts/fetch_caiso_prices.py --node DLAP_SCE-APND --start 2026-04-28 --end 2026-08-30
"""
from __future__ import annotations

import argparse
import io
import json
import time
import urllib.error
import urllib.request
import zipfile
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd

try:  # verify TLS against the OS trust store (needed behind TLS-inspecting networks); never disable verification
    import truststore
    truststore.inject_into_ssl()
except ImportError:
    pass

LA = ZoneInfo('America/Los_Angeles')
BASE = 'https://oasis.caiso.com/oasisapi/SingleZip'
REPORTS = {
    # market: (queryname, version, market_run_id, days per request, intervals per local hour)
    'DAM': ('PRC_LMP', 12, 'DAM', 30, 1),
    'RTM': ('PRC_INTVL_LMP', 3, 'RTM', 7, 12),
}


def gmt_stamp(d: date) -> str:
    """Local midnight of date d, as an OASIS GMT timestamp (handles PST/PDT)."""
    return datetime(d.year, d.month, d.day, tzinfo=LA).astimezone(timezone.utc).strftime('%Y%m%dT%H:%M-0000')


def fetch_zip(market: str, node: str, start: date, end_excl: date, raw_dir: Path,
              pause: float, retries: int = 5) -> bytes:
    query, ver, run_id, _, _ = REPORTS[market]
    cache = raw_dir / f'{market}_{node}_{start}_{end_excl}.zip'
    if cache.exists():
        return cache.read_bytes()
    url = (f'{BASE}?resultformat=6&queryname={query}&version={ver}&market_run_id={run_id}'
           f'&node={node}&startdatetime={gmt_stamp(start)}&enddatetime={gmt_stamp(end_excl)}')
    for attempt in range(retries):
        time.sleep(pause if attempt == 0 else pause * 2 ** attempt)
        try:
            with urllib.request.urlopen(url, timeout=180) as resp:
                data = resp.read()
        except (urllib.error.URLError, TimeoutError) as e:
            print(f'  {market} {start}: request failed ({e}); retrying')
            continue
        names = zipfile.ZipFile(io.BytesIO(data)).namelist()
        if names and names[0].endswith('.csv'):
            cache.write_bytes(data)
            return data
        # OASIS returns an XML error document inside the zip (e.g. rate limit, no data)
        msg = zipfile.ZipFile(io.BytesIO(data)).read(names[0]).decode(errors='replace')
        desc = msg.split('<m:ERR_DESC>')[-1].split('</m:ERR_DESC>')[0] if 'ERR_DESC' in msg else msg[:200]
        print(f'  {market} {start}: OASIS error "{desc}"; retrying')
    raise RuntimeError(f'OASIS request failed after {retries} attempts: {url}')


def parse(market: str, data: bytes) -> pd.DataFrame:
    z = zipfile.ZipFile(io.BytesIO(data))
    df = pd.read_csv(z.open(z.namelist()[0]))
    value_col = 'MW' if 'MW' in df.columns else 'VALUE'  # DAM uses MW, RTM uses VALUE
    df = df[df['LMP_TYPE'] == 'LMP']  # total LMP (energy + congestion + losses + GHG)
    ts = pd.to_datetime(df['INTERVALSTARTTIME_GMT'], utc=True)
    out = pd.DataFrame({
        'market': market,
        'interval_start_utc': ts,
        'interval_start_local': ts.dt.tz_convert(LA),
        'operating_date': pd.to_datetime(df['OPR_DT']).dt.date,
        'price_usd_per_mwh': df[value_col].astype(float),
    })
    return out


def completeness(df: pd.DataFrame, market: str, days: list[date]) -> dict:
    per_hour = REPORTS[market][4]
    counts = df.groupby('operating_date').size()
    missing, partial = [], {}
    for d in days:
        local_midnight = datetime(d.year, d.month, d.day, tzinfo=LA)
        n_hours = int(((local_midnight + timedelta(days=1)).astimezone(timezone.utc)
                       - local_midnight.astimezone(timezone.utc)).total_seconds() // 3600)
        expected = n_hours * per_hour
        got = int(counts.get(d, 0))
        if got == 0:
            missing.append(str(d))
        elif got != expected:
            partial[str(d)] = f'{got}/{expected}'
    return {'n_rows': len(df), 'missing_days': missing, 'partial_days': partial,
            'n_duplicate_intervals': int(df.duplicated('interval_start_utc').sum())}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--node', default='DLAP_SCE-APND',
                   help='CAISO pricing node. Default: SCE default load aggregation point (Caltech is in SCE territory).')
    p.add_argument('--start', required=True, type=date.fromisoformat, help='first local operating date')
    p.add_argument('--end', required=True, type=date.fromisoformat, help='last local operating date (inclusive)')
    p.add_argument('--out', default='data/caiso')
    p.add_argument('--pause', type=float, default=6.0, help='seconds between OASIS requests')
    args = p.parse_args()

    out, raw = Path(args.out), Path(args.out) / 'raw'
    raw.mkdir(parents=True, exist_ok=True)
    days = [args.start + timedelta(days=i) for i in range((args.end - args.start).days + 1)]
    frames, checks = [], {}
    for market, (_, _, _, chunk, _) in REPORTS.items():
        parts = []
        for i in range(0, len(days), chunk):
            s, e = days[i], min(days[i] + timedelta(days=chunk), args.end + timedelta(days=1))
            print(f'{market} {s} .. {e - timedelta(days=1)}', flush=True)
            parts.append(parse(market, fetch_zip(market, args.node, s, e, raw, args.pause)))
        df = pd.concat(parts).drop_duplicates('interval_start_utc').sort_values('interval_start_utc')
        df = df[df.operating_date.isin(days)]
        checks[market] = completeness(df, market, days)
        print(f'  {market}: {checks[market]}')
        frames.append(df)

    tidy = pd.concat(frames, ignore_index=True)
    stem = f'caiso_{args.node}_{args.start}_{args.end}'
    tidy.to_csv(out / f'{stem}.csv', index=False)
    meta = {'node': args.node, 'start': str(args.start), 'end': str(args.end),
            'reports': {m: {'queryname': q, 'version': v, 'market_run_id': r}
                        for m, (q, v, r, _, _) in REPORTS.items()},
            'downloaded_utc': datetime.now(timezone.utc).isoformat(timespec='seconds'),
            'source': BASE, 'checks': checks}
    (out / f'{stem}.json').write_text(json.dumps(meta, indent=2))
    print(f'Saved {out / stem}.csv ({len(tidy)} rows) and .json')


if __name__ == '__main__':
    main()
