import numpy as np
import pandas as pd
from glide_path import FinancialGoal, build_glide_path_weights


def simulate_goal_paths(
    goal: FinancialGoal,
    mean_returns_annual: pd.Series,
    cov_matrix_annual: pd.DataFrame,
    growth_tickers: list[str],
    defensive_tickers: list[str],
    n_sims: int = 2000,
    seed: int = 42,
) -> dict:
    """執行目標導向滑降路徑蒙地卡羅模擬，回傳達成率、分位數與資產路徑。"""
    rng = np.random.default_rng(seed)
    tickers = growth_tickers + defensive_tickers
    mu_mo = (mean_returns_annual[tickers].values) / 12.0
    cov_mo = (cov_matrix_annual.loc[tickers, tickers].values) / 12.0

    weights_yearly = build_glide_path_weights(goal, growth_tickers, defensive_tickers)[tickers].values
    total_months = goal.years * 12

    # 路徑矩陣：shape = (n_sims, total_months + 1)
    wealth = np.zeros((n_sims, total_months + 1), dtype=float)
    wealth[:, 0] = goal.initial_capital

    for m in range(1, total_months + 1):
        yr_idx = min((m - 1) // 12, goal.years - 1)
        w = weights_yearly[yr_idx]

        port_mu = float(w @ mu_mo)
        port_var = float(w @ cov_mo @ w)
        port_sd = np.sqrt(max(port_var, 1e-12))

        r_m = rng.normal(loc=port_mu, scale=port_sd, size=n_sims)
        wealth[:, m] = np.maximum((wealth[:, m - 1] + goal.monthly_contrib) * (1.0 + r_m), 0.0)

    ending_wealth = wealth[:, -1]
    success_rate = float(np.mean(ending_wealth >= goal.target_amount))

    return {
        "goal_name": goal.name,
        "target_amount": goal.target_amount,
        "success_rate": success_rate,
        "p10_end": float(np.percentile(ending_wealth, 10)),
        "p50_end": float(np.percentile(ending_wealth, 50)),
        "p90_end": float(np.percentile(ending_wealth, 90)),
        "shortfall_p50": float(max(0.0, goal.target_amount - np.percentile(ending_wealth, 50))),
        "paths": wealth,
    }


def suggest_adjustments(
    goal: FinancialGoal,
    mean_returns_annual: pd.Series,
    cov_matrix_annual: pd.DataFrame,
    growth_tickers: list[str],
    defensive_tickers: list[str],
    target_success: float = 0.80,
) -> dict:
    """當達成率不足時，試算「增加每月投入」或「延後目標年數」的替代方案。"""
    base = simulate_goal_paths(goal, mean_returns_annual, cov_matrix_annual, growth_tickers, defensive_tickers)
    if base["success_rate"] >= target_success:
        return {
            "current_success_rate": base["success_rate"],
            "needed": False,
            "extra_monthly_needed": 0.0,
            "extra_years_needed": 0,
        }

    # 1. 試算需要多存多少月繳金額（每次加 1,000）
    extra_pmt = 0
    pmt_rate = base["success_rate"]
    while pmt_rate < target_success and extra_pmt <= 50000:
        extra_pmt += 1000
        test_goal = FinancialGoal(
            name=goal.name,
            target_amount=goal.target_amount,
            years=goal.years,
            monthly_contrib=goal.monthly_contrib + extra_pmt,
            initial_capital=goal.initial_capital,
            growth_start=goal.growth_start,
            growth_end=goal.growth_end,
            gamma=goal.gamma,
        )
        pmt_rate = simulate_goal_paths(
            test_goal, mean_returns_annual, cov_matrix_annual, growth_tickers, defensive_tickers, n_sims=1000
        )["success_rate"]

    # 2. 試算需要延後幾年（最多延後 10 年）
    extra_yrs = 0
    yr_rate = base["success_rate"]
    while yr_rate < target_success and extra_yrs < 10:
        extra_yrs += 1
        test_goal = FinancialGoal(
            name=goal.name,
            target_amount=goal.target_amount,
            years=goal.years + extra_yrs,
            monthly_contrib=goal.monthly_contrib,
            initial_capital=goal.initial_capital,
            growth_start=goal.growth_start,
            growth_end=goal.growth_end,
            gamma=goal.gamma,
        )
        yr_rate = simulate_goal_paths(
            test_goal, mean_returns_annual, cov_matrix_annual, growth_tickers, defensive_tickers, n_sims=1000
        )["success_rate"]

    return {
        "current_success_rate": base["success_rate"],
        "needed": True,
        "extra_monthly_needed": extra_pmt,
        "pmt_adjusted_rate": pmt_rate,
        "extra_years_needed": extra_yrs,
        "yr_adjusted_rate": yr_rate,
    }