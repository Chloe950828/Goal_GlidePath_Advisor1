import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
import yfinance as yf

from glide_path import FinancialGoal, build_glide_path_weights
from monte_carlo import simulate_goal_paths, suggest_adjustments
from backtest import run_historical_backtest
from pathlib import Path
import matplotlib.font_manager as fm

# 設定中文字型與負號正常顯示，避免圖表中文變成方塊（本機與雲端皆適用）
font_path = Path(__file__).parent / "fonts" / "NotoSansTC-Regular.ttf"
if font_path.exists():
    fm.fontManager.addfont(str(font_path))
    prop = fm.FontProperties(fname=str(font_path))
    plt.rcParams["font.family"] = prop.get_name()
    plt.rcParams["font.sans-serif"] = [prop.get_name(), "DejaVu Sans"]
else:
    plt.rcParams["font.sans-serif"] = ["Microsoft JhengHei", "PingFang TC", "Noto Sans CJK TC", "DejaVu Sans"]

plt.rcParams["axes.unicode_minus"] = False
st.set_page_config(page_title="目標導向與滑降路徑理財機器人", layout="wide")
st.title("目標導向與滑降路徑理財機器人（Goal-Based & Glide-Path Advisor）")
st.caption("設定多個財務目標與滑降節奏，即時模擬達成機率、資產路徑與調整建議，並匯出 CSV 報表。")

growth_tickers = ["SPY", "EFA", "EEM"]
defensive_tickers = ["AGG", "GLD"]
all_tickers = growth_tickers + defensive_tickers


@st.cache_data(show_spinner="正在下載市場歷史資料...")
def load_market_stats(tickers: list[str], start_date: str = "2020-01-01", end_date: str = "2025-12-31"):
    raw = yf.download(tickers, start=start_date, end=end_date, auto_adjust=True, progress=False)
    prices = raw["Close"][tickers].dropna()
    daily_ret = prices.pct_change().dropna()
    mean_annual = daily_ret.mean() * 252
    cov_annual = daily_ret.cov() * 252
    return mean_annual, cov_annual


mean_annual, cov_annual = load_market_stats(all_tickers)

if "goals_data" not in st.session_state:
    st.session_state.goals_data = [
        {
            "name": "買房頭期款",
            "target_amount": 2_500_000,
            "years": 10,
            "monthly_contrib": 15_000,
            "initial_capital": 200_000,
            "growth_start": 0.75,
            "growth_end": 0.25,
            "gamma": 1.5,
        },
        {
            "name": "海外留學／進修",
            "target_amount": 1_200_000,
            "years": 5,
            "monthly_contrib": 12_000,
            "initial_capital": 100_000,
            "growth_start": 0.60,
            "growth_end": 0.20,
            "gamma": 1.3,
        },
    ]

# 側邊欄：新增目標
with st.sidebar:
    st.header("新增財務目標")
    new_name = st.text_input("目標名稱", value="退休準備金")
    new_target = st.number_input("目標金額", min_value=50_000, max_value=100_000_000, value=6_000_000, step=100_000)
    new_years = st.slider("剩餘年數", min_value=1, max_value=40, value=20)
    new_pmt = st.number_input("每月投入金額", min_value=0, max_value=1_000_000, value=12_000, step=1_000)
    new_init = st.number_input("初始投入資金", min_value=0, max_value=50_000_000, value=150_000, step=50_000)
    new_growth_start = st.slider("初始成長比重", min_value=0.05, max_value=0.95, value=0.75, step=0.05)
    new_growth_end = st.slider("到期成長比重", min_value=0.05, max_value=0.95, value=0.20, step=0.05)
    new_gamma = st.slider("滑降曲率 gamma（>1 前期偏成長、後期加速降風險）", min_value=0.5, max_value=3.0, value=1.5, step=0.1)

    if st.button("＋ 加入目標清單", use_container_width=True):
        st.session_state.goals_data.append({
            "name": new_name.strip() or f"目標_{len(st.session_state.goals_data) + 1}",
            "target_amount": float(new_target),
            "years": int(new_years),
            "monthly_contrib": float(new_pmt),
            "initial_capital": float(new_init),
            "growth_start": float(new_growth_start),
            "growth_end": float(new_growth_end),
            "gamma": float(new_gamma),
        })
        st.rerun()

    st.divider()
    n_sims = st.select_slider("蒙地卡羅模擬次數", options=[500, 1000, 2000, 5000], value=2000)
    target_success = st.slider("建議達成率門檻", min_value=0.50, max_value=0.95, value=0.80, step=0.05)

# 主畫面：逐一微調現有目標滑桿
st.subheader("1. 調整你的財務目標與滑降參數")

remove_idx = None
for idx, g_item in enumerate(st.session_state.goals_data):
    with st.expander(f"目標 {idx + 1}：{g_item['name']}（{g_item['years']} 年｜目標 {g_item['target_amount']:,.0f}）", expanded=True):
        c1, c2, c3 = st.columns(3)
        with c1:
            g_item["name"] = st.text_input("名稱", value=g_item["name"], key=f"name_{idx}")
            g_item["target_amount"] = st.slider(
                "目標金額",
                min_value=50_000,
                max_value=50_000_000,
                value=int(g_item["target_amount"]),
                step=50_000,
                key=f"target_{idx}",
            )
        with c2:
            g_item["years"] = st.slider(
                "剩餘年數",
                min_value=1,
                max_value=40,
                value=int(g_item["years"]),
                key=f"years_{idx}",
            )
            g_item["monthly_contrib"] = st.slider(
                "每月投入",
                min_value=0,
                max_value=300_000,
                value=int(g_item["monthly_contrib"]),
                step=1_000,
                key=f"pmt_{idx}",
            )
        with c3:
            g_item["growth_start"] = st.slider(
                "初始成長比重",
                min_value=0.05,
                max_value=0.95,
                value=float(g_item["growth_start"]),
                step=0.05,
                key=f"g_start_{idx}",
            )
            g_item["growth_end"] = st.slider(
                "到期成長比重",
                min_value=0.05,
                max_value=0.95,
                value=float(g_item["growth_end"]),
                step=0.05,
                key=f"g_end_{idx}",
            )
            g_item["gamma"] = st.slider(
                "滑降快慢（gamma）",
                min_value=0.5,
                max_value=3.0,
                value=float(g_item["gamma"]),
                step=0.1,
                key=f"gamma_{idx}",
            )

        if len(st.session_state.goals_data) > 1 and st.button("移除此目標", key=f"del_{idx}"):
            remove_idx = idx

if remove_idx is not None:
    st.session_state.goals_data.pop(remove_idx)
    st.rerun()

run_clicked = st.button("開始模擬並產生報表", type="primary")

if run_clicked or "last_results" in st.session_state:
    if run_clicked:
        summary_rows = []
        detail_blocks = []

        for g_item in st.session_state.goals_data:
            goal = FinancialGoal(
                name=g_item["name"],
                target_amount=float(g_item["target_amount"]),
                years=int(g_item["years"]),
                monthly_contrib=float(g_item["monthly_contrib"]),
                initial_capital=float(g_item["initial_capital"]),
                growth_start=float(g_item["growth_start"]),
                growth_end=float(g_item["growth_end"]),
                gamma=float(g_item["gamma"]),
            )
            sim = simulate_goal_paths(goal, mean_annual, cov_annual, growth_tickers, defensive_tickers, n_sims=n_sims)
            adj = suggest_adjustments(
                goal, mean_annual, cov_annual, growth_tickers, defensive_tickers, target_success=target_success
            )
            gp_df = build_glide_path_weights(goal, growth_tickers, defensive_tickers)

            summary_rows.append({
                "Goal": goal.name,
                "Years": goal.years,
                "Target": round(goal.target_amount, 0),
                "Monthly_Contrib": round(goal.monthly_contrib, 0),
                "Growth_Start": goal.growth_start,
                "Growth_End": goal.growth_end,
                "Gamma": goal.gamma,
                "Success_Rate": round(sim["success_rate"] * 100, 1),
                "P10_End": round(sim["p10_end"], 0),
                "P50_End": round(sim["p50_end"], 0),
                "P90_End": round(sim["p90_end"], 0),
                "Add_Monthly_Needed": adj["extra_monthly_needed"] if adj["needed"] else 0,
                "Delay_Years_Needed": adj["extra_years_needed"] if adj["needed"] else 0,
            })
            detail_blocks.append((goal, sim, adj, gp_df))

        st.session_state.last_results = {
            "summary_df": pd.DataFrame(summary_rows),
            "detail_blocks": detail_blocks,
        }

    res = st.session_state.last_results
    summary_df = res["summary_df"]

    st.subheader("2. 多目標模擬總覽與報表匯出")
    st.dataframe(summary_df, use_container_width=True)

    csv_bytes = summary_df.to_csv(index=False, encoding="utf-8-sig").encode("utf-8-sig")
    st.download_button(
        label="下載模擬結果 CSV 報表",
        data=csv_bytes,
        file_name="glide_path_goals_report.csv",
        mime="text/csv",
    )

    st.subheader("3. 各目標滑降曲線與達成機率圖")
    for goal, sim, adj, gp_df in res["detail_blocks"]:
        st.markdown(f"### {goal.name}（達成機率：{sim['success_rate']:.1%}）")
        if adj["needed"]:
            st.warning(
                f"目前達成率低於 {target_success:.0%} 門檻：建議**每月多存 {adj['extra_monthly_needed']:,.0f}**（預估可達 {adj['pmt_adjusted_rate']:.1%}），"
                f"或**延後 {adj['extra_years_needed']} 年**（預估可達 {adj['yr_adjusted_rate']:.1%}）。"
            )
        else:
            st.success(f"目前配置與投入節奏已達 {target_success:.0%} 達成率門檻。")

        col_left, col_right = st.columns(2)

        with col_left:
            fig, ax = plt.subplots(figsize=(6.5, 3.8))
            ax.plot(range(goal.years + 1), gp_df["Growth_Total"] * 100, marker="o", label="成長型比重 (%)")
            ax.plot(range(goal.years + 1), gp_df["Defensive_Total"] * 100, marker="s", label="防禦型比重 (%)")
            ax.set_title(f"滑降路徑：{goal.name}")
            ax.set_xlabel("年數")
            ax.set_ylabel("配置比重 (%)")
            ax.set_ylim(0, 100)
            ax.grid(True, linestyle="--", alpha=0.5)
            ax.legend()
            plt.tight_layout()
            st.pyplot(fig)
            plt.close(fig)

        with col_right:
            paths = sim["paths"]
            months_axis = np.arange(paths.shape[1]) / 12.0
            p10 = np.percentile(paths, 10, axis=0)
            p50 = np.percentile(paths, 50, axis=0)
            p90 = np.percentile(paths, 90, axis=0)

            fig, ax = plt.subplots(figsize=(6.5, 3.8))
            ax.fill_between(months_axis, p10, p90, alpha=0.2, label="P10 - P90 區間")
            ax.plot(months_axis, p50, linewidth=2, label="中位數 (P50)")
            ax.axhline(goal.target_amount, linestyle="--", color="red", label="目標金額")
            ax.set_title(f"資產預測：{goal.name}（達成率 {sim['success_rate']:.1%}）")
            ax.set_xlabel("年數")
            ax.set_ylabel("組合價值")
            ax.grid(True, linestyle="--", alpha=0.5)
            ax.legend()
            plt.tight_layout()
            st.pyplot(fig)
            plt.close(fig)
            bt = run_historical_backtest(goal, growth_tickers, defensive_tickers)
            st.markdown(
            f"**歷史真實行情回測（回溯 {goal.years} 年）**："
            f"總投入本金 `{bt['total_invested']:,.0f}` ｜ "
            f"歷史期末資產 `{bt['end_value']:,.0f}`（{'達標' if bt['achieved'] else '未達標'}）｜ "
            f"期間最大回檔 `{bt['max_drawdown']:.1%}`"
        )
        fig_bt, ax_bt = plt.subplots(figsize=(10, 3.0))
        ax_bt.plot(bt["dates"], bt["values"], color="#2ca02c", linewidth=2, label="歷史回測資產淨值")
        ax_bt.axhline(goal.target_amount, linestyle="--", color="red", label="目標金額")
        ax_bt.set_title(f"歷史回測走勢：{goal.name}")
        ax_bt.set_ylabel("組合價值")
        ax_bt.grid(True, linestyle="--", alpha=0.5)
        ax_bt.legend()
        plt.tight_layout()
        st.pyplot(fig_bt)
        plt.close(fig_bt)