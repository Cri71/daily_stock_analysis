from datetime import datetime, timezone
from types import SimpleNamespace
from unittest.mock import Mock, call

import pandas as pd
import pytest

from data_provider.base import DataFetcherManager, normalize_stock_code
from data_provider.longbridge_fetcher import LongbridgeFetcher, _to_longbridge_symbol
from data_provider.realtime_types import RealtimeSource
from data_provider.yfinance_fetcher import YfinanceFetcher
from data_provider.yfinance_fundamental_adapter import _convert_to_yf_symbol
from src.core.trading_calendar import get_market_for_stock
from src.services.stock_list_parser import parse_analysis_target
from src.storage import DatabaseManager


@pytest.mark.parametrize(("code", "longbridge", "yahoo"), [
    ("BRKB", "BRK.B.US", "BRK-B"),
    ("BRKA", "BRK.A.US", "BRK-A"),
    ("AAPL", "AAPL.US", "AAPL"),
    ("AAPL.US", "AAPL.US", "AAPL"),
    ("BRKB.US", "BRK.B.US", "BRK-B"),
    ("BRK.B", "BRK.B.US", "BRK-B"),
    ("BRK-B", "BRK.B.US", "BRK-B"),
    ("BRK.B.US", "BRK.B.US", "BRK-B"),
    ("BRK-B.US", "BRK.B.US", "BRK-B"),
    ("BF.B.US", "BF.B.US", "BF-B"),
    ("GOOGL", "GOOGL.US", "GOOGL"),
])
def test_us_provider_symbols_preserve_internal_code(code, longbridge, yahoo):
    canonical_id = "BRK.B" if code == "BRK-B" else code
    assert parse_analysis_target(code).canonical_id == canonical_id
    assert normalize_stock_code(code) == code
    assert get_market_for_stock(code) == "us"
    assert _to_longbridge_symbol(code) == longbridge
    assert YfinanceFetcher()._convert_stock_code(code) == yahoo
    assert _convert_to_yf_symbol(code) == yahoo


@pytest.fixture
def market_data(monkeypatch):
    pytest.importorskip("longbridge.openapi")
    fetcher = LongbridgeFetcher()
    monkeypatch.setattr(fetcher, "_available", True)
    ctx = Mock()
    monkeypatch.setattr(fetcher, "_get_ctx", lambda: ctx)
    manager = DataFetcherManager([fetcher, YfinanceFetcher()])
    return manager, ctx


def test_longbridge_requests_provider_symbol_and_stores_under_internal_code(market_data, tmp_path):
    manager, ctx = market_data
    ctx.history_candlesticks_by_date.return_value = [SimpleNamespace(
        timestamp=datetime(2026, 11, 25, 5, tzinfo=timezone.utc),
        open=576, high=581, low=573, close=579, volume=4000000, turnover=2320000000,
    )]
    ctx.quote.return_value = [SimpleNamespace(
        symbol="BRK.B.US", last_done=579, prev_close=577, open=576,
        high=581, low=573, volume=4000000, turnover=2320000000,
    )]
    ctx.static_info.return_value = [SimpleNamespace(
        symbol="BRK.B.US", name_en="Berkshire Hathaway B", total_shares=2000000000,
        eps_ttm=20, bps=300,
    )]
    ctx.history_candlesticks_by_offset.return_value = []

    code = "BRKB"
    day = "2026-11-25"
    df, source = manager.get_daily_data(code, start_date=day, end_date=day)
    assert ctx.history_candlesticks_by_date.call_args.args[0] == "BRK.B.US"
    assert source == "LongbridgeFetcher"

    quote = manager.get_realtime_quote(code, analysis_target=parse_analysis_target(code))
    ctx.quote.assert_called_once_with(["BRK.B.US"])
    ctx.static_info.assert_called_once_with(["BRK.B.US"])
    assert quote.code == code
    assert quote.source == RealtimeSource.LONGBRIDGE
    assert quote.fallback_from is None

    DatabaseManager.reset_instance()
    try:
        db = DatabaseManager(db_url=f"sqlite:///{(tmp_path / 'stocks.db').as_posix()}")
        assert db.save_daily_data(df, code, source) == 1
        row, = db.get_latest_data(code)
        assert (row.code, row.canonical_id, row.data_source, row.close) == (code, code, source, 579)
        assert not db.get_latest_data("BRK.B.US")
    finally:
        DatabaseManager.reset_instance()


def test_yfinance_fallback_after_longbridge_failure(market_data, monkeypatch, caplog):
    manager, ctx = market_data
    ctx.history_candlesticks_by_date.side_effect = RuntimeError("invalid symbol")
    ctx.quote.return_value = []

    import yfinance as yf

    bars = pd.DataFrame(
        {"Open": [576], "High": [581], "Low": [573], "Close": [579], "Volume": [4000000]},
        index=pd.DatetimeIndex(["2026-11-25"], name="Date"),
    )
    download = Mock(return_value=bars)
    ticker = Mock(return_value=SimpleNamespace(
        fast_info=SimpleNamespace(last_price=579, previous_close=577, last_volume=4000000),
        info={"currency": "USD", "shortName": "Berkshire Hathaway B"},
    ))
    monkeypatch.setattr(yf, "download", download)
    monkeypatch.setattr(yf, "Ticker", ticker)

    code = "BRKB"
    df, source = manager.get_daily_data(code, start_date="2026-11-25", end_date="2026-11-26")
    assert ctx.history_candlesticks_by_date.call_args.args[0] == "BRK.B.US"
    assert "invalid symbol" in caplog.text
    assert source == "YfinanceFetcher"
    assert df.iloc[-1]["close"] == 579
    assert download.call_args.kwargs["tickers"] == "BRK-B"
    ticker.reset_mock()

    quote = manager.get_realtime_quote(code, analysis_target=parse_analysis_target(code))
    ctx.quote.assert_called_once_with(["BRK.B.US"])
    assert ticker.call_args_list
    assert ticker.call_args_list == [call("BRK-B")] * ticker.call_count
    assert quote.code == code
    assert quote.price == 579
    assert quote.source == RealtimeSource.FALLBACK
    assert quote.fallback_from == "longbridge"
