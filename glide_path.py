from dataclasses import dataclass
import numpy as np
import pandas as pd


@dataclass
class FinancialGoal:
    name: str
    target_amount: float
    years: int
    monthly_contrib: float
    initial_capital: float = 0.0
    growth_start: float = 0.75
    growth_end: float = 0.25
    gamma: float = 1.5


def build_glide_path_weights(
    goal: FinancialGoal,
    growth_tickers: list[str],
    defensive_tickers: list[str],
    growth_splits: list[float] | None = None,
    defensive_splits: list[float] | None = None,
) -> pd.DataFrame:
    """產出每年（共 years + 1 個時間點）的各資產配置權重表。"""
    if goal.years <= 0:
        raise ValueError("目標年限必須大於 0")

    if growth_splits is None:
        growth_splits = [1.0 / len(growth_tickers)] * len(growth_tickers)
    if defensive_splits is None:
        defensive_splits = [1.0 / len(defensive_tickers)] * len(defensive_tickers)

    if not np.isclose(sum(growth_splits), 1.0) or not np.isclose(sum(defensive_splits), 1.0):
        raise ValueError("成長型與防禦型子資產權重各自加總必須為 1")

    all_tickers = growth_tickers + defensive_tickers
    rows = []

    for year in range(goal.years + 1):
        progress = year / goal.years
        w_growth = goal.growth_end + (goal.growth_start - goal.growth_end) * ((1.0 - progress) ** goal.gamma)
        w_defensive = 1.0 - w_growth

        weights = {}
        for t, s in zip(growth_tickers, growth_splits):
            weights[t] = w_growth * s
        for t, s in zip(defensive_tickers, defensive_splits):
            weights[t] = w_defensive * s

        weights["Growth_Total"] = w_growth
        weights["Defensive_Total"] = w_defensive
        rows.append(weights)

    df = pd.DataFrame(rows, index=[f"Year_{y}" for y in range(goal.years + 1)])
    return df[all_tickers + ["Growth_Total", "Defensive_Total"]]