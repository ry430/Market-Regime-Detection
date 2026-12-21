import pandas as pd

from examples.analyze_ohlcv_csv import load_ohlcv_csv


def test_chunked_runner_selects_reproducible_date_window(tmp_path):
    rows = []
    for day in pd.date_range("2024-08-12", periods=5, freq="D"):
        for minute in range(40):
            close = 100 + minute * 0.1
            timestamp = day + pd.Timedelta(hours=9, minutes=minute)
            rows.append({
                "Date": day.strftime("%Y%m%d"),
                "Time": timestamp.strftime("%H%M%S"),
                "Open": close,
                "High": close + 0.2,
                "Low": close - 0.2,
                "Close": close + 0.1,
                "Volume": minute + 1,
            })
    path = tmp_path / "bars.csv"
    pd.DataFrame(rows).to_csv(path, index=False)

    first, first_dates = load_ohlcv_csv(path, sample_days=2, seed=7, chunk_size=25)
    second, second_dates = load_ohlcv_csv(path, sample_days=2, seed=7, chunk_size=31)

    assert first_dates == second_dates
    assert len(first) == 80
    assert first.index.is_monotonic_increasing
    assert list(first.columns) == ["open", "high", "low", "close", "volume"]
    pd.testing.assert_frame_equal(first, second)
