import numpy as np
import pandas as pd
import yfinance as yf

from glide_path import FinancialGoal, build_glide_path_weights


def run_historical_backtest(
    goal: FinancialGoal,
    growth_tickers: list[str],
    defensive_tickers: list[str],
    end_date: str = "2025-12-31",
) -> dict:
    """使用過去真實歷史月報酬，回測該目標滑降策略的實際資金走勢與最大回檔。"""
    all_tickers = growth_tickers + defensive_tickers
    total_months = goal.years * 12

    # 多抓一年緩衝以確保有足夠的完整月份
    end_ts = pd.to_datetime(end_date)
    start_ts = end_ts - pd.DateOffset(years=goal.years + 1)

    raw = yf.download(
        all_tickers,
        start=start_ts.strftime("%Y-%m-%d"),
        end=end_ts.strftime("%Y-%m-%d"),
        auto_adjust=True,
        progress=False,
    )
    prices = raw["Close"][all_tickers].dropna()
    monthly_prices = prices.resample("ME").last()
    monthly_ret = monthly_prices.pct_change().dropna().tail(total_months)

    actual_months = len(monthly_ret)
    gp_df = build_glide_path_weights(goal, growth_tickers, defensive_tickers)

    portfolio_values = [goal.initial_capital]
    val = goal.initial_capital

    for m in range(actual_months):
        year_idx = min(m // 12, len(gp_df) - 1)
        weights = gp_df.iloc[year_idx][all_tickers].values.astype(float)
        r_vec = monthly_ret.iloc[m][all_tickers].values.astype(float)
        port_r = float(np.dot(weights, r_vec))

        val = (val + goal.monthly_contrib) * (1.0 + port_r)
        portfolio_values.append(val)

    values_arr = np.array(portfolio_values)
    running_max = np.maximum.accumulate(values_arr)
    drawdowns = (values_arr - running_max) / running_max
    max_drawdown = float(np.min(drawdowns))

    total_invested = goal.initial_capital + goal.monthly_contrib * actual_months
    end_value = float(values_arr[-1])
    achieved = end_value >= goal.target_amount

    return {
        "dates": [monthly_ret.index[0] - pd.DateOffset(months=1)] + list(monthly_ret.index),
        "values": values_arr,
        "end_value": end_value,
        "total_invested": total_invested,
        "max_drawdown": max_drawdown,
        "achieved": achieved,
    }