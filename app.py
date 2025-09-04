# app.py
from __future__ import annotations
import io
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
from datetime import date

from backtest_engine import backtest, Costs  # uses your previous file

st.set_page_config(page_title="Portfolio Backtester", layout="wide")
st.title("📈 Portfolio Backtester (Streamlit)")

# --- Sidebar: Inputs ---
st.sidebar.header("Parameters")

start_capital = st.sidebar.number_input(
    "Start Capital", min_value=0.0, value=100000.0, step=1000.0, format="%.2f"
)

col1, col2 = st.sidebar.columns(2)
with col1:
    start_date = st.date_input("Start", value=date(2015,1,1))
with col2:
    end_date = st.date_input("End", value=date.today())

rebal = st.sidebar.selectbox(
    "Rebalance Frequency",
    options=["Monthly", "Quarterly", "Yearly", "Buy & Hold"],
    index=0,
)
rebal_map = {"Monthly": "M", "Quarterly": "Q", "Yearly": "Y", "Buy & Hold": None}
rebal_freq = rebal_map[rebal]

st.sidebar.subheader("Costs")
fee_fixed = st.sidebar.number_input("Fixed fee per trade (ccy)", value=0.0, step=0.1, format="%.4f")
fee_bps = st.sidebar.number_input("Fee (bps)", value=1.0, step=0.5, format="%.2f")
slippage_bps = st.sidebar.number_input("Slippage (bps)", value=1.0, step=0.5, format="%.2f")

allow_fractional = st.sidebar.checkbox("Allow fractional shares", value=True)

st.sidebar.markdown("---")
normalize_weights = st.sidebar.checkbox("Auto-normalize weights to sum=1", value=True)

# --- Portfolio editor ---
st.subheader("Portfolio (tickers & weights)")
st.caption("Edit the table below. Example: SPY 0.7, AGG 0.3")
default_df = pd.DataFrame(
    {"ticker": ["SPY", "AGG"], "weight": [0.7, 0.3]}
)
portfolio_df = st.data_editor(
    default_df, num_rows="dynamic",
    column_config={
        "ticker": st.column_config.TextColumn("Ticker", help="Yahoo Finance symbol"),
        "weight": st.column_config.NumberColumn("Weight", format="%.6f"),
    },
    key="pf_editor"
)

# Validate portfolio
portfolio_df = portfolio_df.dropna(subset=["ticker", "weight"])
portfolio_df["ticker"] = portfolio_df["ticker"].str.strip()
portfolio_df = portfolio_df[portfolio_df["ticker"] != ""]
if portfolio_df.empty:
    st.warning("Please provide at least one (ticker, weight).")
    st.stop()

if normalize_weights:
    total_w = portfolio_df["weight"].sum()
    if total_w != 0:
        portfolio_df["weight"] = portfolio_df["weight"] / total_w
else:
    s = portfolio_df["weight"].sum()
    if abs(s - 1.0) > 1e-6:
        st.error(f"Weight sum must equal 1. Current sum: {s:.6f}")
        st.stop()

portfolio = dict(zip(portfolio_df["ticker"], portfolio_df["weight"]))

# --- Run backtest ---
run = st.button("🚀 Run Backtest", type="primary")

if run:
    with st.spinner("Running backtest..."):
        try:
            res = backtest(
                start_capital=start_capital,
                portfolio=portfolio,
                start=str(start_date),
                end=str(end_date),
                rebal=rebal_freq,
                costs=Costs(fee_fixed=fee_fixed, fee_bps=fee_bps, slippage_bps=slippage_bps),
                allow_fractional=allow_fractional,
            )
        except Exception as e:
            st.error(f"Backtest failed: {e}")
            st.stop()

    # --- Results ---
    equity = res["equity"]
    weights = res["weights"]
    positions = res["positions"]
    trades_cash = res["trades_cash"]
    prices = res["prices"]
    stats = res["stats"]

    st.success("Done!")

    # Top KPIs
    kcol1, kcol2, kcol3, kcol4, kcol5 = st.columns(5)
    kcol1.metric("CAGR", f"{stats['CAGR']*100:.2f}%")
    kcol2.metric("Ann. Vol", f"{stats['AnnVol']*100:.2f}%")
    kcol3.metric("Sharpe", f"{stats['Sharpe']:.2f}")
    kcol4.metric("Max Drawdown", f"{stats['MaxDrawdown']*100:.2f}%")
    kcol5.metric("Total Return", f"{stats['TotalReturn']*100:.2f}%")

    # Equity curve
    st.subheader("Equity Curve")
    fig1, ax1 = plt.subplots()
    equity.plot(ax=ax1)
    ax1.set_xlabel("Date")
    ax1.set_ylabel("Equity")
    ax1.set_title("Equity Curve")
    st.pyplot(fig1)

    # Weights over time
    st.subheader("Weights Over Time")
    fig2, ax2 = plt.subplots()
    weights.plot(ax=ax2)
    ax2.set_xlabel("Date")
    ax2.set_ylabel("Weight")
    ax2.set_title("Actual Weights")
    st.pyplot(fig2)

    with st.expander("Show Trades (cash impact per rebalance)"):
        st.dataframe(trades_cash[trades_cash.abs().sum(axis=1) > 0].round(4))

    with st.expander("Show Positions (shares)"):
        st.dataframe(positions.tail(20).round(6))

    with st.expander("Show Prices (Adj Close)"):
        st.dataframe(prices.tail(20).round(6))

    # Downloads
    st.subheader("Download Results")
    def _csv_bytes(df_or_series):
        if isinstance(df_or_series, pd.Series):
            out = df_or_series.to_frame(name=df_or_series.name or "value")
        else:
            out = df_or_series
        buf = io.StringIO()
        out.to_csv(buf)
        return buf.getvalue().encode()

    st.download_button("Download Equity CSV", data=_csv_bytes(equity), file_name="equity.csv")
    st.download_button("Download Weights CSV", data=_csv_bytes(weights), file_name="weights.csv")
    st.download_button("Download Positions CSV", data=_csv_bytes(positions), file_name="positions.csv")
    st.download_button("Download Trades CSV", data=_csv_bytes(trades_cash), file_name="trades.csv")
