from datetime import datetime, timezone

import pandas as pd
import pytest

from scripts.forecast_stock import (
    MODEL_SPECS,
    make_context,
    next_trading_days,
    parse_args,
    parse_chart_payload,
    resolve_device,
)


def _payload(market_state: str = "CLOSED") -> dict:
    timestamps = [
        int(pd.Timestamp("2026-12-23 14:30:00", tz="UTC").timestamp()),
        int(pd.Timestamp("2026-12-24 14:30:00", tz="UTC").timestamp()),
    ]
    return {
        "chart": {
            "result": [
                {
                    "meta": {
                        "exchangeName": "NMS",
                        "exchangeTimezoneName": "America/New_York",
                        "currency": "USD",
                        "marketState": market_state,
                    },
                    "timestamp": timestamps,
                    "indicators": {
                        "quote": [
                            {
                                "open": [700.0, 730.0],
                                "high": [705.0, 740.0],
                                "low": [695.0, 728.0],
                                "close": [702.0, 736.0],
                                "volume": [1000.0, 2000.0],
                            }
                        ]
                    },
                }
            ],
            "error": None,
        }
    }


def test_parse_chart_payload_builds_model_features():
    df, meta = parse_chart_payload(
        _payload(), now_utc=datetime(2026, 12, 25, tzinfo=timezone.utc)
    )

    assert meta["currency"] == "USD"
    assert [str(date.date()) for date in df["date"]] == ["2026-12-23", "2026-12-24"]
    assert df.columns.tolist() == [
        "date",
        "open",
        "high",
        "low",
        "close",
        "volume",
        "amount",
    ]
    expected_amount = df["volume"] * df[["open", "high", "low", "close"]].mean(axis=1)
    pd.testing.assert_series_equal(
        df["amount"], expected_amount, check_names=False
    )


def test_parse_chart_payload_drops_forming_daily_bar():
    payload = _payload(market_state="REGULAR")
    df, _ = parse_chart_payload(
        payload, now_utc=datetime(2026, 12, 24, 15, 0, tzinfo=timezone.utc)
    )

    assert [str(date.date()) for date in df["date"]] == ["2026-12-23"]

    # After the close, the same-day bar is complete and must be retained.
    payload["chart"]["result"][0]["meta"]["marketState"] = "POST"
    df, _ = parse_chart_payload(
        payload, now_utc=datetime(2026, 12, 24, 22, 0, tzinfo=timezone.utc)
    )
    assert [str(date.date()) for date in df["date"]] == ["2026-12-23", "2026-12-24"]


def test_next_trading_days_skips_weekends_and_us_holidays():
    dates = next_trading_days(pd.Timestamp("2026-12-24"), 5)

    assert [date.strftime("%Y-%m-%d") for date in dates] == [
        "2026-12-28",
        "2026-12-29",
        "2026-12-30",
        "2026-12-31",
        "2027-01-04",
    ]


def test_make_context_validates_lookback_and_values():
    df, _ = parse_chart_payload(
        _payload(), now_utc=datetime(2026, 12, 25, tzinfo=timezone.utc)
    )

    with pytest.raises(ValueError):
        make_context(df, lookback=513)
    with pytest.raises(ValueError, match="Need 3 daily bars"):
        make_context(df, lookback=3)

    context = make_context(df, lookback=2)
    assert len(context) == 2
    assert context["date"].is_monotonic_increasing


def test_model_and_device_are_selectable():
    small_args = parse_args(["--symbol", "META"])
    assert small_args.model == "small"
    assert small_args.device == "auto"
    assert small_args.model_id == "NeoQuasar/Kronos-small"

    base_args = parse_args(["--symbol", "META", "--model", "base", "--device", "cuda"])
    assert base_args.model == "base"
    assert base_args.model_id == "NeoQuasar/Kronos-base"
    assert base_args.model_params == "102.3M"
    assert base_args.model_revision == MODEL_SPECS["base"]["revision"]
    assert base_args.tokenizer_id == "NeoQuasar/Kronos-Tokenizer-base"
    assert base_args.device == "cuda"


def test_resolve_device_cpu_and_explicit_cuda_failure(monkeypatch):
    import scripts.forecast_stock as forecast_stock

    assert resolve_device("cpu") == "cpu"
    monkeypatch.setattr(forecast_stock.torch.cuda, "is_available", lambda: False)
    assert resolve_device("auto") == "cpu"
    with pytest.raises(RuntimeError, match="CUDA was requested"):
        resolve_device("cuda")
