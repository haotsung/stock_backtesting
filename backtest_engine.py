# backtest_engine.py
from __future__ import annotations
import pandas as pd
import numpy as np
import yfinance as yf
from dataclasses import dataclass
from typing import Dict, Optional, Literal

RebalFreq = Optional[Literal["M", "Q", "Y"]]  # Month/quarter/year, "None" means buy and hold

@dataclass
class Costs:
    fee_fixed: float = 0.0      # Fixed fee per transaction (currency unit)
    fee_bps: float = 0.0        # Fees/Taxes (bps, 1 bps = 0.01%)
    slippage_bps: float = 0.0   # Slippage (bps)

def fetch_prices(tickers, start, end, interval="1d") -> pd.DataFrame:
    """
    Gets the adjusted close price (Adj Close). Includes split/dividend reinvestment effects.
    """
    data = yf.download(tickers, start=start, end=end, interval=interval, auto_adjust=False, progress=False)
    px = data["Adj Close"].copy()
    if isinstance(px, pd.Series):  # Convert to DataFrame when single target
        px = px.to_frame()
    px = px.dropna(how="all")
    return px

def performance_stats(equity: pd.Series, rf: float = 0.0, periods_per_year: int = 252) -> Dict[str, float]:
    """Calculate common performance metrics. rf is the annualized risk-free rate (e.g. 0.02 represents 2%)"""
    ret = equity.pct_change().dropna()
    ann_ret = (1 + ret).prod() ** (periods_per_year / ret.shape[0]) - 1
    ann_vol = ret.std() * np.sqrt(periods_per_year)
    sharpe = np.nan
    if ann_vol > 0:
        sharpe = (ann_ret - rf) / ann_vol
    # Maximum drawdown
    roll_max = equity.cummax()
    dd = equity / roll_max - 1.0
    max_dd = dd.min()
    # Drawndon length
    end_idx = dd.idxmin()
    start_idx = (equity.loc[:end_idx].cummax().idxmax())
    dd_days = (end_idx - start_idx).days if pd.notna(end_idx) else np.nan
    return {
        "CAGR": float(ann_ret),
        "AnnVol": float(ann_vol),
        "Sharpe": float(sharpe),
        "MaxDrawdown": float(max_dd),
        "MaxDD_Days": float(dd_days),
        "TotalReturn": float(equity.iloc[-1]/equity.iloc[0]-1),
    }

def _apply_costs(notional: float, costs: Costs) -> float:
    """
    The transaction notional amount (>0 for buy, <0 for sell) returns the actual amount paid/received (including direction) after fees and slippage.
    Fees and slippage increase buying costs and reduce selling revenue.
    """
    if notional == 0:
        return 0.0
    sign = 1 if notional > 0 else -1
    abs_notional = abs(notional)
    pct_cost = (costs.fee_bps + costs.slippage_bps) / 10000.0
    cash_impact = abs_notional * (1 + pct_cost if sign > 0 else 1 - pct_cost)
    cash_impact += costs.fee_fixed  # Fixed fee
    return sign * cash_impact

def backtest(
    start_capital: float,
    portfolio: Dict[str, float],
    start: str,
    end: str,
    rebal: RebalFreq = "M",          # "M"/"Q"/"Y"/None
    costs: Costs = Costs(),           # transaction costs
    allow_fractional: bool = True,    # Odd lots allowed
    cash_symbol: Optional[str] = None # If provided, cash positions will be added to the DataFrame
) -> Dict[str, pd.DataFrame | pd.Series | Dict[str, float]]:
    """
    Simple weighted backtesting: Reposition by weight and rebalance to the target weight based on the rebalance period.
    Returns: equity (equity curve), weights (actual weights), positions (number of shares held), trades (nominal transactions/cash impact per period), 
             prices (prices), stats (performance metrics).
    """
    assert abs(sum(portfolio.values()) - 1.0) < 1e-6, "Portfolio weights must sum to 1"
    tickers = list(portfolio.keys())
    prices = fetch_prices(tickers, start, end)
    prices = prices.dropna(how="any")  # Simplified processing: requires prices to be available at the same time
    if prices.empty:
        raise ValueError("No price data available, please confirm the stock code or time range.")

    # Create a rebalance date index
    if rebal is None:
        rebal_dates = [prices.index[0]]  # Initial opening only
    else:
        rebal_dates = prices.resample(rebal).last().index.tolist()
        if rebal_dates[0] != prices.index[0]:
            rebal_dates = [prices.index[0]] + rebal_dates
        rebal_dates = [d for d in rebal_dates if d in prices.index]

    weights_target = pd.Series(portfolio)
    positions = pd.DataFrame(0.0, index=prices.index, columns=tickers)  # Number of shares
    weights_real = pd.DataFrame(0.0, index=prices.index, columns=tickers)
    trades_cash = pd.DataFrame(0.0, index=prices.index, columns=tickers)  # Cash flow per period and per target (including costs/slippage)
    cash = start_capital

    # Rebalancing point by point: adjust the portfolio to the target weight
    for i, dt in enumerate(prices.index):
        px = prices.loc[dt]
        port_val = (positions.loc[dt] * px).sum() + cash

        if dt in rebal_dates:
            target_val = port_val * weights_target
            curr_val = positions.loc[dt] * px
            delta_val = target_val - curr_val  # Notional difference (positive = buy, negative = sell)

            # Converted to change in number of shares
            delta_shares = delta_val / px
            if not allow_fractional:
                delta_shares = np.sign(delta_shares) * np.floor(abs(delta_shares))

            # Cash impact of transaction (including costs/slippage)
            cash_impact = []
            for tkr, d_sh in delta_shares.items():
                notion = float(d_sh) * float(px[tkr])
                cash_impact.append(_apply_costs(notion, costs))
            cash_change = -np.sum(cash_impact)  # Cash on hand = Cash - Trading expenses (negative for purchases)
            # Record trade (using actual cash impact to allocate to each target)
            trades_cash.loc[dt, :] = -np.array(cash_impact)

            # Update shares and cash
            if i < len(prices.index) - 1:
                next_dt = prices.index[i+1]
                positions.loc[next_dt] = positions.loc[dt] + delta_shares
            cash += cash_change
        else:
            # Non-rebalancing day: the previous day's positions are used
            if i < len(prices.index) - 1:
                positions.loc[prices.index[i+1]] = positions.loc[dt]

        # Calculate the actual weight of the current period
        port_val = (positions.loc[dt] * px).sum() + cash
        if port_val > 0:
            weights_real.loc[dt] = (positions.loc[dt] * px) / port_val

    equity = (positions * prices).sum(axis=1) + cash
    if cash_symbol:
        prices_with_cash = prices.copy()
        prices_with_cash[cash_symbol] = 1.0
    stats = performance_stats(equity)

    return {
        "equity": equity,
        "weights": weights_real,
        "positions": positions,
        "trades_cash": trades_cash,
        "prices": prices,
        "stats": stats,
    }

# ---- Example ----
if __name__ == "__main__":
    portfolio = {"SPY": 0.7, "AGG": 0.3}
    res = backtest(
        start_capital=100_000,
        portfolio=portfolio,
        start="2015-01-01",
        end="2025-09-01",
        rebal="M",  
        costs=Costs(fee_fixed=0.0, fee_bps=1.0, slippage_bps=1.0),  
        allow_fractional=True
    )
    print("== Stats ==")
    for k, v in res["stats"].items():
        print(f"{k:>14}: {v: .4f}")

    print("\nEquity tail:\n", res["equity"].tail())

