"""Fetch real UK market data from no-key public APIs (Elexon BMRS + Open-Meteo).

All timestamps are handled in UTC internally and converted to Europe/London
only for calendar features / display. Settlement periods are half-hourly.
Raw downloads are cached under data/raw/ (gitignored).
"""
from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor
from datetime import date, timedelta
from pathlib import Path

import pandas as pd
import requests

ELEXON = "https://data.elexon.co.uk/bmrs/api/v1"
OPEN_METEO_ARCHIVE = "https://archive-api.open-meteo.com/v1/archive"
OPEN_METEO_FORECAST = "https://api.open-meteo.com/v1/forecast"
LONDON = {"latitude": 51.5074, "longitude": -0.1278}
ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw"
PROCESSED = ROOT / "data" / "processed"

session = requests.Session()
session.headers.update({"User-Agent": "gridstress-uk/0.1 (portfolio project)"})


def _get_json(url: str, params: dict | None = None) -> dict:
    resp = session.get(url, params=params, timeout=60)
    resp.raise_for_status()
    return resp.json()


def _chunks(start: date, end: date, days: int = 28):
    cur = start
    while cur <= end:
        nxt = min(cur + timedelta(days=days - 1), end)
        yield cur, nxt
        cur = nxt + timedelta(days=1)


def fetch_demand(start: date, end: date) -> pd.DataFrame:
    """National demand outturn (INDO), MW, half-hourly."""
    frames = []
    for a, b in _chunks(start, end):
        payload = _get_json(
            f"{ELEXON}/demand/outturn",
            {"settlementDateFrom": a.isoformat(), "settlementDateTo": b.isoformat(),
             "format": "json"},
        )
        frames.append(pd.DataFrame(payload["data"]))
    df = pd.concat(frames, ignore_index=True)
    out = pd.DataFrame({
        "timestamp_utc": pd.to_datetime(df["startTime"], utc=True),
        "demand_mw": pd.to_numeric(df["initialDemandOutturn"], errors="coerce"),
    })
    return out.drop_duplicates("timestamp_utc").sort_values("timestamp_utc")


def fetch_system_prices(start: date, end: date) -> pd.DataFrame:
    """Imbalance (system) price, GBP/MWh, half-hourly. One request per day."""
    days = [start + timedelta(days=i) for i in range((end - start).days + 1)]

    def one(day: date) -> pd.DataFrame:
        payload = _get_json(
            f"{ELEXON}/balancing/settlement/system-prices/{day.isoformat()}",
            {"format": "json"},
        )
        return pd.DataFrame(payload["data"])

    with ThreadPoolExecutor(max_workers=8) as pool:
        frames = list(pool.map(one, days))
    df = pd.concat(frames, ignore_index=True)
    out = pd.DataFrame({
        "timestamp_utc": pd.to_datetime(df["startTime"], utc=True),
        "system_price_gbp_mwh": pd.to_numeric(df["systemSellPrice"], errors="coerce"),
        "net_imbalance_volume_mwh": pd.to_numeric(
            df.get("netImbalanceVolume"), errors="coerce"),
    })
    return out.drop_duplicates("timestamp_utc").sort_values("timestamp_utc")


def fetch_wind_generation(start: date, end: date) -> pd.DataFrame:
    """Actual wind generation (offshore + onshore), MW (hourly AGPT, interpolated to half-hourly)."""
    rows = []
    for a, b in _chunks(start, end):
        payload = _get_json(
            f"{ELEXON}/generation/actual/per-type",
            {"from": f"{a.isoformat()}T00:00:00Z",
             "to": f"{(b + timedelta(days=1)).isoformat()}T00:00:00Z",
             "format": "json"},
        )
        for record in payload["data"]:
            wind = sum(
                item["quantity"] for item in record["data"]
                if item["psrType"] in ("Wind Offshore", "Wind Onshore")
            )
            rows.append({"timestamp_utc": record["startTime"], "wind_mw": wind})
    out = pd.DataFrame(rows)
    out["timestamp_utc"] = pd.to_datetime(out["timestamp_utc"], utc=True)
    out = out.drop_duplicates("timestamp_utc").sort_values("timestamp_utc")
    # AGPT is hourly; interpolate onto the half-hourly settlement grid.
    out = out.set_index("timestamp_utc")
    grid = pd.date_range(out.index.min(), out.index.max(), freq="30min", tz="UTC")
    return (out.reindex(grid).interpolate(method="time")
            .rename_axis("timestamp_utc").reset_index())


def _weather_frame(payload: dict) -> pd.DataFrame:
    hourly = payload["hourly"]
    df = pd.DataFrame({
        "timestamp_utc": pd.to_datetime(hourly["time"], utc=True),
        "temperature_c": hourly["temperature_2m"],
        "wind_speed_kmh": hourly["wind_speed_10m"],
    })
    # Hourly -> half-hourly by interpolation on a regular grid.
    df = df.set_index("timestamp_utc").sort_index()
    grid = pd.date_range(df.index.min(), df.index.max(), freq="30min", tz="UTC")
    return df.reindex(grid).interpolate(method="time").rename_axis("timestamp_utc").reset_index()


def fetch_weather_history(start: date, end: date) -> pd.DataFrame:
    payload = _get_json(OPEN_METEO_ARCHIVE, {
        **LONDON, "start_date": start.isoformat(), "end_date": end.isoformat(),
        "hourly": "temperature_2m,wind_speed_10m", "timezone": "UTC",
    })
    return _weather_frame(payload)


def fetch_weather_forecast() -> pd.DataFrame:
    """Recent + forecast London weather (for the next-24h risk outlook)."""
    payload = _get_json(OPEN_METEO_FORECAST, {
        **LONDON, "hourly": "temperature_2m,wind_speed_10m",
        "past_days": 14, "forecast_days": 3, "timezone": "UTC",
    })
    return _weather_frame(payload)


def build_dataset(start: date, end: date, use_cache: bool = True) -> pd.DataFrame:
    """Merge demand, price, wind and weather on half-hourly UTC timestamps."""
    RAW.mkdir(parents=True, exist_ok=True)
    PROCESSED.mkdir(parents=True, exist_ok=True)
    cache = PROCESSED / f"market_{start.isoformat()}_{end.isoformat()}.parquet.csv"
    if use_cache and cache.exists():
        df = pd.read_csv(cache, parse_dates=["timestamp_utc"])
        df["timestamp_utc"] = pd.to_datetime(df["timestamp_utc"], utc=True)
        return df

    demand = fetch_demand(start, end)
    prices = fetch_system_prices(start, end)
    wind = fetch_wind_generation(start, end)
    weather = fetch_weather_history(start, end)
    # Archive weather lags a few days; top up with the forecast API's recent past.
    recent = fetch_weather_forecast()
    weather = (pd.concat([weather, recent], ignore_index=True)
               .drop_duplicates("timestamp_utc", keep="last")
               .sort_values("timestamp_utc"))

    df = demand.merge(prices, on="timestamp_utc", how="inner")
    df = df.merge(wind, on="timestamp_utc", how="left")
    df = df.merge(weather, on="timestamp_utc", how="left")
    df = df.sort_values("timestamp_utc").reset_index(drop=True)
    df.to_csv(cache, index=False)
    (RAW / "sources.json").write_text(json.dumps({
        "demand": f"{ELEXON}/demand/outturn",
        "system_price": f"{ELEXON}/balancing/settlement/system-prices/{{date}}",
        "wind": f"{ELEXON}/generation/actual/per-type",
        "weather": OPEN_METEO_ARCHIVE,
        "start": start.isoformat(), "end": end.isoformat(), "rows": len(df),
    }, indent=2))
    return df
