#!/usr/bin/env python
# coding: utf-8

# # Regime-Switching Multi-Asset Portfolio Allocation Engine
# ## Master Pipeline — Production Architecture
# 
# **Single standalone notebook** that runs the entire winning architecture
# top-to-bottom with no manual intervention: fetches live market data,
# repairs known vendor data glitches, engineers no-lookahead regime
# features, fits a walk-forward Hidden Markov Model with a 65%-confidence
# hysteresis filter, solves a regime-conditioned convex portfolio problem at
# every rebalance, and runs a friction-aware backtest against two static
# benchmarks.
# 
# This consolidates the validated research conducted across Stages 1–6A of
# this project. Stage 6B (a 100-day SMA trend override) and Stage 6C
# (Ledoit-Wolf shrinkage + an L1 turnover penalty) were tested and rejected —
# 6B introduced a severe whipsaw failure mode in choppy markets that more
# than doubled Max Drawdown, and 6C was a statistical null. **Stage 6A's 65%
# probability hysteresis filter is the only variant that improved on the
# naive baseline without sacrificing drawdown protection**, and is the sole
# mechanism productionized here.
# 
# Running this notebook top-to-bottom regenerates every file this project
# depends on: `data/pipeline_output.parquet`, `results/final_performance_table.csv`,
# `results/regime_classification_chart.png`, and
# `results/net_equity_and_drawdown_chart.png`.

# ## 1. Imports & Configuration

# In[1]:


import warnings

import numpy as np
import pandas as pd
import yfinance as yf
import cvxpy as cp
import matplotlib
matplotlib.use("Agg")  # non-interactive backend so this runs headless as a plain script
import matplotlib.pyplot as plt
from hmmlearn.hmm import GaussianHMM

warnings.filterwarnings("ignore")


# In[2]:


# --- Universe & date range -------------------------------------------------
TICKERS = {
    "NIFTY": "NIFTYBEES.NS",
    "GOLD": "GOLDBEES.NS",
    "LIQUID": "LIQUIDBEES.NS",
    "VIX": "^INDIAVIX",
}
START_DATE = "2014-01-01"
END_DATE = "2023-12-31"
ASSET_COLS = ["NIFTY", "GOLD", "LIQUID"]

# --- Feature engineering -----------------------------------------------------
ROLL_WINDOW = 20
VIX_SMOOTH_WINDOW = 5
EXPANDING_MIN_PERIODS = 63
FEATURE_COLS = ["nifty_momentum_20d_z", "nifty_vol_20d_z", "vix_5d_avg_z"]
VOL_COL_IDX = FEATURE_COLS.index("nifty_vol_20d_z")

# --- HMM walk-forward ---------------------------------------------------------
N_STATES = 3
INITIAL_TRAIN_WINDOW = 756
STEP_SIZE = 20
RANDOM_STATE = 42
HYSTERESIS_TAU = 0.65

# --- Portfolio optimization ----------------------------------------------------
LOOKBACK_WINDOW = 252
TRADING_DAYS_PER_YEAR = 252
COV_SHRINKAGE_EPS = 1e-4
FEE_RATE = 0.0010

STATIC_60_40_TARGET = np.array([0.60, 0.00, 0.40])
EQUAL_WEIGHT_TARGET = np.array([1 / 3, 1 / 3, 1 / 3])

# --- Paths ----------------------------------------------------------------------
DATA_OUTPUT_PATH = "../data/pipeline_output.parquet"
METRICS_CSV_PATH = "../results/final_performance_table.csv"
REGIME_CHART_PATH = "../results/regime_classification_chart.png"
EQUITY_CHART_PATH = "../results/net_equity_and_drawdown_chart.png"

REGIME_NAMES = {0: "Bull / Calm", 1: "Bear / Uncertain", 2: "Crisis / Panic"}
REGIME_COLORS = {0: "green", 1: "gold", 2: "red"}
SERIES_COLORS = {"Dynamic": "#2a78d6", "Static 60/40": "#e34948", "Equal-Weight": "#4a3aa7"}


# ## 2. Data Ingestion & Glitch Repair
# 
# Fetches 10 years of daily adjusted prices for the NIFTY/Gold/Bonds ETF
# universe plus India VIX. `yfinance` has a known bad-tick issue on these NSE
# ETFs around corporate-action dates — both `NIFTYBEES.NS` and `GOLDBEES.NS`
# show a spurious ~90%+ price collapse-and-recovery on 2019-12-19/20 that is
# not a real market move.
# 
# A naive "flag an extreme day-over-day return" filter cannot fix this
# correctly: it flags the day the glitch *starts* but also flags the day it
# *reverts* (since reverting from a bad low value also looks like an extreme
# return), so it ends up repairing the wrong endpoint. Instead we use a
# **Hampel filter**: each price is compared to the centered rolling median of
# a small local window; a point is flagged only if it disagrees with days on
# *both* sides. This correctly isolates the two genuinely bad ticks and
# leaves every real move — including the March 2020 COVID crash — untouched,
# since a sustained crash is trend-consistent with its neighborhood, not a
# 2-day round trip.

# In[3]:


def fetch_prices(tickers: dict, start: str, end: str) -> pd.DataFrame:
    raw = yf.download(list(tickers.values()), start=start, end=end,
                       auto_adjust=True, progress=False, group_by="column")
    close = raw["Close"].copy()
    inverse_map = {v: k for k, v in tickers.items()}
    close = close.rename(columns=inverse_map)[list(tickers.keys())]
    return close


def repair_price_glitches(prices: pd.DataFrame, cols: list,
                           window: int = 5, threshold: float = 0.15) -> pd.DataFrame:
    """Hampel filter: flag a price as a bad tick if it deviates from the
    centered rolling median of its local neighborhood by more than
    `threshold`, then repair via forward-fill."""
    out = prices.copy()
    for col in cols:
        local_median = out[col].rolling(window, center=True, min_periods=3).median()
        deviation = (out[col] - local_median).abs() / local_median
        bad_mask = deviation > threshold
        out.loc[bad_mask, col] = np.nan
    out[cols] = out[cols].ffill()
    return out


def clean_prices(prices: pd.DataFrame) -> pd.DataFrame:
    cleaned = prices.sort_index().ffill()
    return cleaned.dropna(how="any")


prices = fetch_prices(TICKERS, START_DATE, END_DATE)
prices = repair_price_glitches(prices, ASSET_COLS)
prices = clean_prices(prices)
print(f"Loaded and cleaned {prices.shape[0]} trading days "
      f"({prices.index.min().date()} to {prices.index.max().date()})")


# ## 3. Stationary Feature Engineering (No Lookahead Bias)
# 
# Daily log returns for the three ETFs, then three NIFTY regime features —
# 20-day momentum, 20-day annualized realized volatility, and a 5-day
# smoothed VIX — each standardized with an **expanding** (not global) z-score
# (`min_periods=63`, one quarter). An expanding window only ever uses data
# through the current day, so no future distributional information leaks
# into a feature the HMM will consume.

# In[4]:


def add_log_returns(df: pd.DataFrame, asset_cols: list) -> pd.DataFrame:
    out = df.copy()
    for col in asset_cols:
        out[f"{col}_logret"] = np.log(out[col] / out[col].shift(1))
    return out


def build_nifty_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["nifty_momentum_20d"] = out["NIFTY_logret"].rolling(ROLL_WINDOW, min_periods=ROLL_WINDOW).sum()
    out["nifty_vol_20d"] = (out["NIFTY_logret"].rolling(ROLL_WINDOW, min_periods=ROLL_WINDOW).std()
                             * np.sqrt(TRADING_DAYS_PER_YEAR))
    out["vix_5d_avg"] = out["VIX"].rolling(VIX_SMOOTH_WINDOW, min_periods=VIX_SMOOTH_WINDOW).mean()
    return out


def expanding_zscore(series: pd.Series, min_periods: int) -> pd.Series:
    mean = series.expanding(min_periods=min_periods).mean()
    std = series.expanding(min_periods=min_periods).std()
    return (series - mean) / std


df = add_log_returns(prices, ASSET_COLS)
df = build_nifty_features(df)
for raw_col in ["nifty_momentum_20d", "nifty_vol_20d", "vix_5d_avg"]:
    df[f"{raw_col}_z"] = expanding_zscore(df[raw_col], EXPANDING_MIN_PERIODS)

df.to_parquet(DATA_OUTPUT_PATH)
print(f"Saved cleaned, feature-engineered dataset to {DATA_OUTPUT_PATH}")

features = df[FEATURE_COLS].dropna()
X = features.values
dates = features.index
log_returns = df[[f"{a}_logret" for a in ASSET_COLS]]
log_returns.columns = ASSET_COLS
simple_returns = np.exp(log_returns) - 1

print(f"Usable feature rows: {len(features)} of {len(df)}")
print(f"Walk-forward steps: {len(range(INITIAL_TRAIN_WINDOW, len(X), STEP_SIZE))}")


# ## 4. Walk-Forward HMM Regime Classifier with 65% Hysteresis
# 
# Every 20 trading days, a fresh `GaussianHMM(n_components=3, covariance_type="full")`
# is fit **only on history up to that day** — never on anything from the
# rebalance day onward. Because a freshly-fit HMM assigns arbitrary state
# indices, every fit is immediately re-labeled by sorting `model.means_` on
# the volatility feature: lowest vol → 0 (Bull), middle → 1 (Bear), highest →
# 2 (Crisis).
# 
# **Hysteresis filter**: rather than always taking the hard argmax/Viterbi
# state, we extract the posterior probability distribution
# (`model.predict_proba`) for the rebalance day and only switch the active
# regime if a challenger state clears a 65% posterior probability. Otherwise
# the previous regime — and its portfolio weights — are retained unchanged,
# which eliminates the re-optimization noise a fresh trailing-covariance
# estimate would otherwise inject even when nothing regime-relevant actually
# changed.

# In[5]:


def map_states_by_volatility(model: GaussianHMM, vol_col_idx: int) -> dict:
    vol_means = model.means_[:, vol_col_idx]
    ascending_state_order = np.argsort(vol_means)
    return {raw_state: regime for regime, raw_state in enumerate(ascending_state_order)}


def estimate_mu_sigma(rebalance_date, lookback=LOOKBACK_WINDOW):
    pos = log_returns.index.get_loc(rebalance_date)
    trailing = log_returns.iloc[pos - lookback : pos]
    sigma = trailing.cov().values * TRADING_DAYS_PER_YEAR + np.eye(len(ASSET_COLS)) * COV_SHRINKAGE_EPS
    mu = trailing.mean().values * TRADING_DAYS_PER_YEAR
    return mu, sigma


def solve_regime_portfolio(mu: np.ndarray, sigma: np.ndarray, regime: int) -> np.ndarray:
    """Regime-conditioned CVXPY mean-variance optimizer."""
    n = len(mu)
    w = cp.Variable(n, nonneg=True)
    constraints = [cp.sum(w) == 1]

    if regime == 0:      # Bull: maximize quadratic utility, no extra caps
        gamma = 2.0
        objective = cp.Maximize(mu @ w - (gamma / 2) * cp.quad_form(w, sigma))
    elif regime == 1:    # Bear: more risk-averse, equity-capped at 40%
        gamma = 5.0
        constraints.append(w[0] <= 0.40)
        objective = cp.Maximize(mu @ w - (gamma / 2) * cp.quad_form(w, sigma))
    elif regime == 2:    # Crisis: minimum variance, capital preservation
        constraints.append(w[0] <= 0.10)
        constraints.append(w[1] + w[2] >= 0.90)
        objective = cp.Minimize(cp.quad_form(w, sigma))
    else:
        raise ValueError(f"Unrecognized regime: {regime}")

    problem = cp.Problem(objective, constraints)
    problem.solve(solver=cp.OSQP)
    if problem.status not in ("optimal", "optimal_inaccurate"):
        problem.solve(solver=cp.CLARABEL)
    if problem.status not in ("optimal", "optimal_inaccurate"):
        raise RuntimeError(f"Solver failed to converge (status={problem.status})")
    return np.clip(w.value, 0, None)


def run_walk_forward_hysteresis(tau: float = HYSTERESIS_TAU) -> pd.DataFrame:
    weight_cols = ["weight_nifty", "weight_gold", "weight_bonds"]
    oos_index = dates[INITIAL_TRAIN_WINDOW:]
    weights_df = pd.DataFrame(index=oos_index, columns=weight_cols + ["active_regime"], dtype="float64")

    active_regime = None
    current_w = None

    for i, t in enumerate(range(INITIAL_TRAIN_WINDOW, len(X), STEP_SIZE)):
        history = X[:t]
        oos_block = X[t : t + STEP_SIZE]
        rebalance_date = dates[t]

        model = GaussianHMM(n_components=N_STATES, covariance_type="full",
                             n_iter=1000, random_state=RANDOM_STATE)
        model.fit(history)
        mapping = map_states_by_volatility(model, VOL_COL_IDX)

        proba_raw_day_t = model.predict_proba(oos_block)[0]
        regime_proba = np.zeros(N_STATES)
        for raw_state, regime_idx in mapping.items():
            regime_proba[regime_idx] = proba_raw_day_t[raw_state]
        candidate_regime = int(np.argmax(regime_proba))

        if i == 0:
            active_regime = candidate_regime
            switched = True
        elif candidate_regime != active_regime and regime_proba[candidate_regime] >= tau:
            active_regime = candidate_regime
            switched = True
        else:
            switched = False

        if switched or current_w is None:
            mu, sigma = estimate_mu_sigma(rebalance_date)
            current_w = solve_regime_portfolio(mu, sigma, active_regime)

        block_dates = dates[t : t + STEP_SIZE]
        weights_df.loc[block_dates, weight_cols] = current_w
        weights_df.loc[block_dates, "active_regime"] = active_regime

    return weights_df


weights_df = run_walk_forward_hysteresis()
n_steps = len(range(INITIAL_TRAIN_WINDOW, len(X), STEP_SIZE))
print(f"Walk-forward complete: {n_steps} rebalance steps, "
      f"{weights_df.shape[0]} out-of-sample trading days labeled")
print("\nTime spent in each regime (out-of-sample):")
print((weights_df['active_regime'].value_counts(normalize=True).sort_index() * 100)
      .rename(index=REGIME_NAMES).round(1).to_string())


# ## 5. Friction-Aware Backtest
# 
# Log returns are converted to simple returns (`R = e^r - 1`) since
# portfolio weights only combine linearly in simple-return space. A strict
# `.shift(1)` lag ensures day `t`'s return always uses the weight decided
# through day `t-1`. Turnover is the day-over-day change in that lagged
# weight series, and a 10bps-per-unit-of-turnover fee is deducted to produce
# net returns.
# 
# Two static benchmarks are built over the identical timeline: a 60/40
# NIFTY/Bonds mix and an equal-weight 1/3-1/3-1/3 mix, both "rebalanced
# monthly" — since a frozen target weight never generates turnover on its
# own, each benchmark's actual weights are allowed to drift for free between
# rebalances (a standard buy-and-hold drift recursion) and only the
# reset-to-target trade at each 20-day boundary is charged the same fee.

# In[6]:


def backtest_dynamic(weights_df: pd.DataFrame, fee_rate: float = FEE_RATE):
    applied = weights_df[["weight_nifty", "weight_gold", "weight_bonds"]].copy()
    applied.columns = ASSET_COLS
    applied = applied.shift(1)

    turnover = applied.diff().abs().sum(axis=1).fillna(0.0)
    aligned_returns = simple_returns.loc[weights_df.index]

    gross = pd.Series((applied.values * aligned_returns.values).sum(axis=1), index=weights_df.index, name="gross")
    fee = turnover * fee_rate
    net = (gross - fee).rename("net")

    valid = gross.notna()
    return gross[valid], net[valid], turnover[valid]


def build_static_benchmark(target_weights: np.ndarray, returns: pd.DataFrame, step: int, fee_rate: float):
    dates_ = returns.index
    R = returns.values
    n_days, n_assets = R.shape

    applied = np.zeros((n_days, n_assets))
    turnover = np.zeros(n_days)
    current_weight = target_weights.copy()
    applied[0] = current_weight

    for i in range(1, n_days):
        if i % step == 0:
            turnover[i] = np.abs(target_weights - current_weight).sum()
            current_weight = target_weights.copy()
        else:
            drifted = current_weight * (1 + R[i - 1])
            current_weight = drifted / drifted.sum()
        applied[i] = current_weight

    gross = pd.Series((applied * R).sum(axis=1), index=dates_, name="gross")
    turnover = pd.Series(turnover, index=dates_, name="turnover")
    net = (gross - turnover * fee_rate).rename("net")
    return gross, net, turnover


gross_dynamic, net_dynamic, turnover_dynamic = backtest_dynamic(weights_df)
common_index = net_dynamic.index

_, net_6040, turnover_6040 = build_static_benchmark(
    STATIC_60_40_TARGET, simple_returns.loc[common_index], STEP_SIZE, FEE_RATE)
_, net_equal, turnover_equal = build_static_benchmark(
    EQUAL_WEIGHT_TARGET, simple_returns.loc[common_index], STEP_SIZE, FEE_RATE)

print(f"Backtest timeline: {common_index[0].date()} to {common_index[-1].date()} "
      f"({len(common_index)} days, ~{len(common_index)/TRADING_DAYS_PER_YEAR:.2f} years)")


# ## 6. Institutional Performance Scorecard

# In[7]:


def compute_metrics(returns: pd.Series, turnover: pd.Series) -> pd.Series:
    n_years = len(returns) / TRADING_DAYS_PER_YEAR

    ann_return = returns.mean() * TRADING_DAYS_PER_YEAR
    ann_vol = returns.std() * np.sqrt(TRADING_DAYS_PER_YEAR)
    sharpe = ann_return / ann_vol

    cum_growth = (1 + returns).cumprod()
    drawdown = cum_growth / cum_growth.cummax() - 1
    mdd = drawdown.min()
    calmar = ann_return / abs(mdd)

    ann_turnover_pct = (turnover.sum() / n_years) * 100

    return pd.Series({
        "Annualized Return (%)": ann_return * 100,
        "Annualized Volatility (%)": ann_vol * 100,
        "Net Sharpe Ratio": sharpe,
        "Maximum Drawdown (%)": mdd * 100,
        "Calmar Ratio": calmar,
        "Annualized Turnover (%)": ann_turnover_pct,
    })


final_performance_table = pd.DataFrame({
    "Dynamic HMM (Net of Fees)": compute_metrics(net_dynamic, turnover_dynamic),
    "Static 60/40 Benchmark": compute_metrics(net_6040, turnover_6040),
    "Equal-Weight Benchmark": compute_metrics(net_equal, turnover_equal),
})

final_performance_table.to_csv(METRICS_CSV_PATH)
print(f"Saved scorecard to {METRICS_CSV_PATH}\n")
print(final_performance_table.round(3).to_string())


# ## 7. Visualization 1: Regime Classification Chart

# In[8]:


def contiguous_regime_spans(regime: pd.Series):
    spans = []
    run_start, run_value, prev_date = None, None, None
    for date, value in regime.items():
        if value != run_value:
            if run_value is not None and not pd.isna(run_value):
                spans.append((run_start, prev_date, run_value))
            run_start, run_value = date, value
        prev_date = date
    if run_value is not None and not pd.isna(run_value):
        spans.append((run_start, prev_date, run_value))
    return spans


plot_df = df.join(weights_df["active_regime"])

fig, (ax_price, ax_regime) = plt.subplots(
    2, 1, figsize=(14, 8), sharex=True, gridspec_kw={"height_ratios": [1.4, 1]})

ax_price.plot(plot_df.index, plot_df["NIFTY"], color="black", linewidth=1, zorder=3)
for start, end, reg in contiguous_regime_spans(plot_df["active_regime"]):
    ax_price.axvspan(start, end, color=REGIME_COLORS[reg], alpha=0.18, zorder=0)
ax_price.set_title("NIFTYBEES Price with Walk-Forward Detected Regimes (65% Hysteresis)")
ax_price.set_ylabel("Price (INR)")
ax_price.grid(alpha=0.3)
legend_handles = [
    plt.Rectangle((0, 0), 1, 1, color=REGIME_COLORS[r], alpha=0.4, label=REGIME_NAMES[r])
    for r in sorted(REGIME_COLORS)
]
ax_price.legend(handles=legend_handles, loc="upper left")

ax_regime.step(plot_df.index, plot_df["active_regime"], where="post", color="black", linewidth=1)
ax_regime.set_yticks([0, 1, 2])
ax_regime.set_yticklabels([REGIME_NAMES[r] for r in [0, 1, 2]])
ax_regime.set_title("Out-of-Sample Detected Regime")
ax_regime.set_xlabel("Date")
ax_regime.grid(alpha=0.3)

fig.tight_layout()
fig.savefig(REGIME_CHART_PATH, dpi=200, bbox_inches="tight")
plt.show()


# ## 8. Visualization 2: Net Equity Curve & Drawdown Chart

# In[9]:


growth_dynamic = 100 * (1 + net_dynamic).cumprod()
growth_6040 = 100 * (1 + net_6040).cumprod()
growth_equal = 100 * (1 + net_equal).cumprod()

drawdown_dynamic = (growth_dynamic / growth_dynamic.cummax() - 1) * 100
drawdown_6040 = (growth_6040 / growth_6040.cummax() - 1) * 100
drawdown_equal = (growth_equal / growth_equal.cummax() - 1) * 100

fig, (ax_growth, ax_dd) = plt.subplots(2, 1, figsize=(14, 9), sharex=True)

ax_growth.plot(growth_dynamic.index, growth_dynamic, label="Dynamic HMM (Net)",
               color=SERIES_COLORS["Dynamic"], linewidth=1.5)
ax_growth.plot(growth_6040.index, growth_6040, label="Static 60/40",
               color=SERIES_COLORS["Static 60/40"], linewidth=1.5)
ax_growth.plot(growth_equal.index, growth_equal, label="Equal-Weight",
               color=SERIES_COLORS["Equal-Weight"], linewidth=1.5)
ax_growth.set_title("Cumulative Net Equity Curves (Out-of-Sample, $100 start)")
ax_growth.set_ylabel("Portfolio Value ($)")
ax_growth.legend(loc="upper left")
ax_growth.grid(alpha=0.3)

ax_dd.plot(drawdown_dynamic.index, drawdown_dynamic, label="Dynamic HMM (Net)",
           color=SERIES_COLORS["Dynamic"], linewidth=1.2)
ax_dd.plot(drawdown_6040.index, drawdown_6040, label="Static 60/40",
           color=SERIES_COLORS["Static 60/40"], linewidth=1.2)
ax_dd.plot(drawdown_equal.index, drawdown_equal, label="Equal-Weight",
           color=SERIES_COLORS["Equal-Weight"], linewidth=1.2)
ax_dd.set_title("Drawdown from Running Peak")
ax_dd.set_ylabel("Drawdown (%)")
ax_dd.set_xlabel("Date")
ax_dd.legend(loc="lower left")
ax_dd.grid(alpha=0.3)

fig.tight_layout()
fig.savefig(EQUITY_CHART_PATH, dpi=200, bbox_inches="tight")
plt.show()

print(f"\nCOVID-window (2020-02-15 to 2020-06-30) worst drawdown:")
covid_window = slice("2020-02-15", "2020-06-30")
print(f"  Dynamic HMM (Net): {drawdown_dynamic.loc[covid_window].min():.2f}%")
print(f"  Static 60/40:      {drawdown_6040.loc[covid_window].min():.2f}%")
print(f"  Equal-Weight:      {drawdown_equal.loc[covid_window].min():.2f}%")

