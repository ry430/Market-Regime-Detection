"""
data/loader.py

OHLCV ingestion. Standardizes any reasonably-shaped OHLCV CSV to a canonical
DataFrame indexed by timestamp with columns: open, high, low, close, volume.
Exports with separate Date and Time fields are combined into the timestamp.

This module is deliberately data-source-agnostic (spec §6.1) -- it doesn't
know or care whether the CSV came from a real market-data vendor or a
synthetic generator (see examples/generate_synthetic_data.py), as long as
the columns are recognizable OHLCV.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

REQUIRED_COLUMNS = ["open", "high", "low", "close", "volume"]

# Common column-name variants seen "in the wild" -> canonical name.
_COLUMN_ALIASES = {
    "date": "timestamp",
    "datetime": "timestamp",
    "time": "timestamp",
    "adj_close": "adj_close",
    "adjclose": "adj_close",
}


def _normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    df = df.rename(columns=lambda c: c.strip().lower().replace(" ", "_"))
    if "date" in df.columns and "time" in df.columns:
        date_text = df["date"].astype(str).str.strip()
        if date_text.str.fullmatch(r"\d{8}").all():
            dates = pd.to_datetime(date_text, format="%Y%m%d")
        else:
            dates = pd.to_datetime(date_text)

        time_text = df["time"].astype(str).str.strip()
        if time_text.str.fullmatch(r"\d{1,6}").all():
            time_text = time_text.str.zfill(6)
            time_delta = pd.to_timedelta(
                time_text.str.slice(0, 2) + " hours "
                + time_text.str.slice(2, 4) + " minutes "
                + time_text.str.slice(4, 6) + " seconds"
            )
        else:
            time_delta = pd.to_timedelta(time_text)

        if dates.isna().any() or time_delta.isna().any():
            raise ValueError("Date and Time columns must not contain missing values.")

        df["timestamp"] = dates + time_delta
        df = df.drop(columns=["date", "time"])
        return df

    df = df.rename(columns=lambda c: _COLUMN_ALIASES.get(c, c))
    return df


def load_ohlcv(path: str | Path, timestamp_col: str = "timestamp") -> pd.DataFrame:
    """
    Load an OHLCV CSV file and return a DataFrame indexed by a sorted,
    de-duplicated DatetimeIndex with columns: open, high, low, close, volume.

    Parameters
    ----------
    path : str or Path
        Path to a CSV with (at minimum) a date/timestamp column plus open,
        high, low, close, volume (case-insensitive; common spacing variants
        tolerated -- see _COLUMN_ALIASES). Extra columns (e.g. a
        demo-only "true_regime" column) are silently dropped -- this loader
        returns exactly the canonical OHLCV shape every downstream module
        expects.
    timestamp_col : str
        Name of the timestamp column after normalization (default "timestamp").

    Returns
    -------
    pd.DataFrame
        Indexed by timestamp (ascending, unique), columns
        ["open", "high", "low", "close", "volume"], all float.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"OHLCV file not found: {path}")

    df = pd.read_csv(path)
    df = _normalize_columns(df)

    if timestamp_col not in df.columns:
        raise ValueError(
            f"Could not find a timestamp column in {path.name}. "
            f"Columns found: {list(df.columns)}"
        )

    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(
            f"OHLCV file {path.name} is missing required column(s): {missing}. "
            f"Columns found: {list(df.columns)}"
        )

    df[timestamp_col] = pd.to_datetime(df[timestamp_col])
    df = df.set_index(timestamp_col)
    df.index.name = "timestamp"

    df = df[REQUIRED_COLUMNS].astype(float)

    # De-duplicate and sort -- downstream trailing-window features assume a
    # clean, monotonic, unique index.
    df = df[~df.index.duplicated(keep="first")]
    df = df.sort_index()

    if df.isna().any().any():
        n_bad = int(df.isna().any(axis=1).sum())
        raise ValueError(
            f"{n_bad} row(s) in {path.name} contain NaNs after coercion to "
            f"numeric OHLCV columns. Clean the source file before loading."
        )

    return df
