import numpy as np
import pandas as pd

from isingcrowd import prices


def test_the_jump_to_the_next_contract_is_left_out():
    days = pd.bdate_range("2019-04-01", "2019-06-28")
    close = pd.Series(100.0, days)
    close[days > "2019-05-21"] = 110.0          # the June contract of crude oil stopped trading on 21 May
    daily = prices.returns(pd.DataFrame({"CL": close}))["CL"]
    assert np.isnan(daily["2019-05-22"])
    assert daily.drop(pd.Timestamp("2019-05-22")).fillna(0).abs().max() == 0


def test_books_trade_on_the_first_session_of_the_week():
    days = pd.bdate_range("2019-05-20", "2019-06-07").drop(pd.Timestamp("2019-05-27"))
    close = pd.DataFrame({"CL": 1.0, "GC": 1.0}, index=days)
    assert list(prices.trading_days(close)) == list(pd.to_datetime(["2019-05-20", "2019-05-28", "2019-06-03"]))


def test_weekly_returns_add_up_to_the_daily_ones():
    days = pd.bdate_range("2019-01-01", periods=200)
    daily = pd.DataFrame({"GC": np.random.default_rng(2).standard_normal(200) / 100}, index=days)
    grid = prices.trading_days(daily)
    week = prices.weekly(daily, grid)["GC"]
    assert np.isclose(week.iloc[1:].sum(), daily["GC"].loc[grid[0]:grid[-1]].iloc[1:].sum())


def test_volatility_of_a_steady_market():
    days = pd.bdate_range("2017-01-02", periods=800)
    daily = pd.DataFrame({"GC": 0.01 * np.random.default_rng(3).standard_normal(800)}, index=days)
    vol = prices.volatility(daily, days[-1:])["GC"].iloc[0]
    assert abs(vol / (0.01 * np.sqrt(252)) - 1) < 0.15
