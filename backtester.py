"""
Stock Backtesting System with Advanced Analytics
=================================================
Features:
  - CSV-based OHLCV data import
  - Moving Average Crossover signals
  - Sharpe Ratio, Max Drawdown, Win Rate metrics
  - Walk-Forward Testing
  - Telegram notifications with charts
  - Google Colab compatible (optional GPU/TPU)

Author: Generated for client project
"""

# ─────────────────────────────────────────────
# 1. IMPORTS & DEPENDENCIES
# ─────────────────────────────────────────────
import os
import io
import logging
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")          # non-interactive backend (works in Colab)
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import requests

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s"
)
log = logging.getLogger(__name__)


# ─────────────────────────────────────────────
# 2. CONFIGURATION  ← edit these
# ─────────────────────────────────────────────
CONFIG = {
    # Telegram
    "TELEGRAM_BOT_TOKEN": os.getenv("TELEGRAM_BOT_TOKEN", "YOUR_BOT_TOKEN_HERE"),
    "TELEGRAM_CHAT_ID":   os.getenv("TELEGRAM_CHAT_ID",   "YOUR_CHAT_ID_HERE"),

    # Strategy parameters
    "SHORT_WINDOW": 20,        # Fast MA period
    "LONG_WINDOW":  50,        # Slow MA period
    "INITIAL_CAPITAL": 10_000, # Starting capital in USD

    # Walk-Forward
    "WF_TRAIN_MONTHS": 12,     # Training window (months)
    "WF_TEST_MONTHS":  3,      # Test window (months)

    # Risk-free rate for Sharpe (annualised)
    "RISK_FREE_RATE": 0.02,
}


# ─────────────────────────────────────────────
# 3. DATA LOADING
# ─────────────────────────────────────────────
def load_csv(filepath: str) -> pd.DataFrame:
    """
    Load OHLCV data from CSV.

    Expected columns (case-insensitive):
        date, open, high, low, close, volume

    Returns a DataFrame indexed by date, sorted ascending.
    """
    df = pd.read_csv(filepath)

    # Normalise column names
    df.columns = [c.strip().lower() for c in df.columns]

    # Find date column
    date_col = next((c for c in df.columns if "date" in c or "time" in c), None)
    if date_col is None:
        raise ValueError("No date/time column found in CSV.")

    df[date_col] = pd.to_datetime(df[date_col])
    df = df.set_index(date_col).sort_index()

    # Ensure numeric OHLCV
    for col in ["open", "high", "low", "close", "volume"]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    df = df.dropna(subset=["close"])
    log.info(f"Loaded {len(df)} rows from {filepath} "
             f"({df.index[0].date()} → {df.index[-1].date()})")
    return df


# ─────────────────────────────────────────────
# 4. STRATEGY – Moving Average Crossover
# ─────────────────────────────────────────────
def generate_signals(df: pd.DataFrame,
                     short_w: int = None,
                     long_w: int  = None) -> pd.DataFrame:
    """
    Adds MA columns and BUY/SELL signal column to df.
    Signal:  1 = long,  0 = flat,  -1 = short
    """
    short_w = short_w or CONFIG["SHORT_WINDOW"]
    long_w  = long_w  or CONFIG["LONG_WINDOW"]

    df = df.copy()
    df["ma_short"] = df["close"].rolling(short_w).mean()
    df["ma_long"]  = df["close"].rolling(long_w).mean()

    df["signal"] = 0
    df.loc[df["ma_short"] > df["ma_long"], "signal"] = 1
    df.loc[df["ma_short"] < df["ma_long"], "signal"] = -1

    # Signal changes only (entry/exit events)
    df["trade"] = df["signal"].diff().fillna(0)
    return df


# ─────────────────────────────────────────────
# 5. BACKTESTING ENGINE
# ─────────────────────────────────────────────
def run_backtest(df: pd.DataFrame,
                 initial_capital: float = None) -> dict:
    """
    Simulates trades based on signals.
    Returns a dict with equity curve and trade log.
    """
    capital = initial_capital or CONFIG["INITIAL_CAPITAL"]
    position = 0          # shares held
    cash     = capital
    equity   = []
    trades   = []

    for idx, row in df.iterrows():
        price = row["close"]

        # BUY signal
        if row["trade"] == 2 or (row["trade"] == 1 and position == 0):
            shares = cash // price
            if shares > 0:
                cost = shares * price
                cash -= cost
                position += shares
                trades.append({"date": idx, "action": "BUY",
                                "price": price, "shares": shares})

        # SELL signal
        elif row["trade"] == -2 or (row["trade"] == -1 and position > 0):
            revenue = position * price
            cash += revenue
            trades.append({"date": idx, "action": "SELL",
                            "price": price, "shares": position})
            position = 0

        equity.append(cash + position * price)

    df = df.copy()
    df["equity"] = equity
    df["returns"] = df["equity"].pct_change()

    return {
        "df":     df,
        "trades": pd.DataFrame(trades),
        "final_equity": equity[-1] if equity else capital,
    }


# ─────────────────────────────────────────────
# 6. ANALYTICS & METRICS
# ─────────────────────────────────────────────
def compute_metrics(result: dict) -> dict:
    """
    Computes all performance metrics from backtest result.

    Returns:
        Sharpe Ratio, Max Drawdown, Total Return,
        Win Rate, Profit Factor, CAGR, Calmar Ratio
    """
    df      = result["df"]
    trades  = result["trades"]
    capital = CONFIG["INITIAL_CAPITAL"]
    rfr     = CONFIG["RISK_FREE_RATE"]

    equity  = df["equity"]
    returns = df["returns"].dropna()

    # ── Total Return ──────────────────────────
    total_return = (equity.iloc[-1] - capital) / capital * 100

    # ── Sharpe Ratio ─────────────────────────
    excess = returns - rfr / 252        # daily risk-free
    sharpe = (excess.mean() / excess.std() * np.sqrt(252)
              if excess.std() != 0 else 0)

    # ── Max Drawdown ──────────────────────────
    rolling_max = equity.cummax()
    drawdown    = (equity - rolling_max) / rolling_max * 100
    max_dd      = drawdown.min()

    # ── CAGR ─────────────────────────────────
    n_years = len(df) / 252
    cagr    = ((equity.iloc[-1] / capital) ** (1 / n_years) - 1) * 100 if n_years > 0 else 0

    # ── Calmar Ratio ─────────────────────────
    calmar = cagr / abs(max_dd) if max_dd != 0 else 0

    # ── Win Rate & Profit Factor ──────────────
    win_rate     = 0
    profit_factor = 0
    if not trades.empty and "action" in trades.columns:
        sells  = trades[trades["action"] == "SELL"]
        buys   = trades[trades["action"] == "BUY"].reset_index(drop=True)
        sells  = sells.reset_index(drop=True)
        n_pairs = min(len(buys), len(sells))
        if n_pairs > 0:
            pnl = [(sells.loc[i, "price"] - buys.loc[i, "price"]) * sells.loc[i, "shares"]
                   for i in range(n_pairs)]
            wins   = [p for p in pnl if p > 0]
            losses = [p for p in pnl if p <= 0]
            win_rate = len(wins) / n_pairs * 100
            gross_profit = sum(wins)
            gross_loss   = abs(sum(losses))
            profit_factor = gross_profit / gross_loss if gross_loss != 0 else float("inf")

    metrics = {
        "Total Return (%)":  round(total_return, 2),
        "CAGR (%)":          round(cagr, 2),
        "Sharpe Ratio":      round(sharpe, 3),
        "Max Drawdown (%)":  round(max_dd, 2),
        "Calmar Ratio":      round(calmar, 3),
        "Win Rate (%)":      round(win_rate, 2),
        "Profit Factor":     round(profit_factor, 3),
        "Total Trades":      len(trades) // 2,
        "Final Equity ($)":  round(equity.iloc[-1], 2),
    }

    log.info("Metrics computed: " + str(metrics))
    return metrics


# ─────────────────────────────────────────────
# 7. WALK-FORWARD TEST
# ─────────────────────────────────────────────
def walk_forward_test(df: pd.DataFrame) -> pd.DataFrame:
    """
    Splits data into rolling train/test windows and
    runs the backtest on each test segment.

    Returns a DataFrame summarising each window's metrics.
    """
    train_months = CONFIG["WF_TRAIN_MONTHS"]
    test_months  = CONFIG["WF_TEST_MONTHS"]

    results = []
    start   = df.index[0]
    end     = df.index[-1]

    window_start = start
    window_num   = 1

    while True:
        train_end  = window_start + pd.DateOffset(months=train_months)
        test_start = train_end
        test_end   = test_start + pd.DateOffset(months=test_months)

        if test_end > end:
            break

        train_df = df[window_start:train_end]
        test_df  = df[test_start:test_end]

        if len(train_df) < 60 or len(test_df) < 10:
            break

        sig_test = generate_signals(test_df)
        res      = run_backtest(sig_test)
        m        = compute_metrics(res)
        m["Window"] = window_num
        m["Train"]  = f"{window_start.date()} – {train_end.date()}"
        m["Test"]   = f"{test_start.date()} – {test_end.date()}"
        results.append(m)

        window_start += pd.DateOffset(months=test_months)
        window_num   += 1

    wf_df = pd.DataFrame(results)
    log.info(f"Walk-forward completed: {len(wf_df)} windows")
    return wf_df


# ─────────────────────────────────────────────
# 8. CHART GENERATION
# ─────────────────────────────────────────────
def build_charts(df: pd.DataFrame,
                 metrics: dict,
                 wf_df: pd.DataFrame) -> io.BytesIO:
    """
    Creates a 4-panel figure:
      1. Price + MA lines + Buy/Sell markers
      2. Equity curve
      3. Drawdown
      4. Walk-forward returns per window

    Returns a BytesIO PNG buffer ready for Telegram.
    """
    fig, axes = plt.subplots(4, 1, figsize=(14, 18),
                             gridspec_kw={"height_ratios": [3, 2, 1.5, 1.5]})
    fig.patch.set_facecolor("#0d1117")
    for ax in axes:
        ax.set_facecolor("#161b22")
        ax.tick_params(colors="#c9d1d9")
        ax.xaxis.label.set_color("#c9d1d9")
        ax.yaxis.label.set_color("#c9d1d9")
        for spine in ax.spines.values():
            spine.set_edgecolor("#30363d")

    # ── Panel 1: Price + MAs ──────────────────
    ax1 = axes[0]
    ax1.plot(df.index, df["close"],    color="#58a6ff", lw=1.2, label="Close")
    ax1.plot(df.index, df["ma_short"], color="#f78166", lw=1,   label=f"MA{CONFIG['SHORT_WINDOW']}", alpha=0.85)
    ax1.plot(df.index, df["ma_long"],  color="#3fb950", lw=1,   label=f"MA{CONFIG['LONG_WINDOW']}",  alpha=0.85)

    buys  = df[df["trade"] > 0]
    sells = df[df["trade"] < 0]
    ax1.scatter(buys.index,  buys["close"],  marker="^", color="#3fb950", s=60, zorder=5, label="Buy")
    ax1.scatter(sells.index, sells["close"], marker="v", color="#f78166", s=60, zorder=5, label="Sell")
    ax1.set_title("Price & Signals", color="#e6edf3", fontsize=12, pad=8)
    ax1.legend(loc="upper left", facecolor="#21262d", labelcolor="#c9d1d9", fontsize=8)
    ax1.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))

    # ── Panel 2: Equity curve ─────────────────
    ax2 = axes[1]
    ax2.plot(df.index, df["equity"], color="#58a6ff", lw=1.5)
    ax2.axhline(CONFIG["INITIAL_CAPITAL"], color="#8b949e", lw=0.8, ls="--", alpha=0.6)
    ax2.set_title("Equity Curve", color="#e6edf3", fontsize=12, pad=8)
    ax2.set_ylabel("Portfolio ($)", color="#c9d1d9")
    ax2.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))

    # ── Panel 3: Drawdown ─────────────────────
    ax3 = axes[2]
    rolling_max = df["equity"].cummax()
    dd = (df["equity"] - rolling_max) / rolling_max * 100
    ax3.fill_between(df.index, dd, 0, color="#f78166", alpha=0.4)
    ax3.plot(df.index, dd, color="#f78166", lw=0.8)
    ax3.set_title("Drawdown (%)", color="#e6edf3", fontsize=12, pad=8)
    ax3.set_ylabel("Drawdown %", color="#c9d1d9")
    ax3.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))

    # ── Panel 4: Walk-forward returns ─────────
    ax4 = axes[3]
    if wf_df is not None and not wf_df.empty:
        colors = ["#3fb950" if r >= 0 else "#f78166" for r in wf_df["Total Return (%)"]]
        ax4.bar(wf_df["Window"].astype(str), wf_df["Total Return (%)"], color=colors)
        ax4.axhline(0, color="#8b949e", lw=0.8)
        ax4.set_title("Walk-Forward Returns per Window (%)", color="#e6edf3", fontsize=12, pad=8)
        ax4.set_xlabel("Window #", color="#c9d1d9")
        ax4.set_ylabel("Return %", color="#c9d1d9")
    else:
        ax4.text(0.5, 0.5, "No walk-forward data", ha="center", va="center",
                 color="#8b949e", transform=ax4.transAxes)

    plt.tight_layout(pad=3)

    buf = io.BytesIO()
    plt.savefig(buf, format="png", dpi=130, bbox_inches="tight",
                facecolor=fig.get_facecolor())
    plt.close(fig)
    buf.seek(0)
    return buf


# ─────────────────────────────────────────────
# 9. TELEGRAM INTEGRATION
# ─────────────────────────────────────────────
def _tg_url(method: str) -> str:
    token = CONFIG["TELEGRAM_BOT_TOKEN"]
    return f"https://api.telegram.org/bot{token}/{method}"


def send_telegram_message(text: str) -> bool:
    """Send plain text message to Telegram."""
    payload = {
        "chat_id":    CONFIG["TELEGRAM_CHAT_ID"],
        "text":       text,
        "parse_mode": "HTML",
    }
    r = requests.post(_tg_url("sendMessage"), json=payload, timeout=15)
    ok = r.status_code == 200
    if not ok:
        log.error(f"Telegram message failed: {r.text}")
    return ok


def send_telegram_photo(buf: io.BytesIO, caption: str = "") -> bool:
    """Send PNG chart to Telegram."""
    buf.seek(0)
    files   = {"photo": ("chart.png", buf, "image/png")}
    payload = {
        "chat_id":    CONFIG["TELEGRAM_CHAT_ID"],
        "caption":    caption[:1024],
        "parse_mode": "HTML",
    }
    r = requests.post(_tg_url("sendPhoto"), data=payload, files=files, timeout=30)
    ok = r.status_code == 200
    if not ok:
        log.error(f"Telegram photo failed: {r.text}")
    return ok


def format_summary(metrics: dict, wf_df: pd.DataFrame = None) -> str:
    """Formats metrics into a clean Telegram message."""
    emoji = lambda v: "🟢" if v >= 0 else "🔴"

    lines = [
        "📊 <b>Backtesting Report</b>",
        "─────────────────────",
        f"💰 Total Return:   <b>{metrics['Total Return (%)']:+.2f}%</b> {emoji(metrics['Total Return (%)'])}",
        f"📈 CAGR:           <b>{metrics['CAGR (%)']:+.2f}%</b>",
        f"⚡ Sharpe Ratio:   <b>{metrics['Sharpe Ratio']:.3f}</b>",
        f"📉 Max Drawdown:   <b>{metrics['Max Drawdown (%)']:.2f}%</b> 🔴",
        f"🛡 Calmar Ratio:   <b>{metrics['Calmar Ratio']:.3f}</b>",
        f"🎯 Win Rate:       <b>{metrics['Win Rate (%)']:.1f}%</b>",
        f"⚖️ Profit Factor:  <b>{metrics['Profit Factor']:.2f}</b>",
        f"🔄 Total Trades:   <b>{metrics['Total Trades']}</b>",
        f"💵 Final Equity:   <b>${metrics['Final Equity ($)']:,.2f}</b>",
    ]

    if wf_df is not None and not wf_df.empty:
        avg_wf = wf_df["Total Return (%)"].mean()
        lines += [
            "─────────────────────",
            f"🔁 Walk-Forward Avg: <b>{avg_wf:+.2f}%</b> ({len(wf_df)} windows)",
        ]

    return "\n".join(lines)


# ─────────────────────────────────────────────
# 10. MAIN PIPELINE
# ─────────────────────────────────────────────
def run_pipeline(csv_path: str):
    """
    Full pipeline:
      load → signal → backtest → metrics → walk-forward → chart → telegram
    """
    log.info("=" * 60)
    log.info("Starting backtesting pipeline")
    log.info("=" * 60)

    # Load data
    df = load_csv(csv_path)

    # Generate signals
    df = generate_signals(df)

    # Run backtest
    result = run_backtest(df)

    # Compute metrics
    metrics = compute_metrics(result)

    # Walk-forward test
    wf_df = walk_forward_test(df)

    # Build charts
    log.info("Generating charts …")
    chart_buf = build_charts(result["df"], metrics, wf_df)

    # Send to Telegram
    log.info("Sending to Telegram …")
    summary = format_summary(metrics, wf_df)
    send_telegram_message(summary)
    send_telegram_photo(chart_buf, caption="📊 Backtest Chart – Full Analysis")

    log.info("Pipeline complete ✓")
    return metrics, wf_df


# ─────────────────────────────────────────────
# ENTRYPOINT
# ─────────────────────────────────────────────
if __name__ == "__main__":
    import sys
    csv_file = sys.argv[1] if len(sys.argv) > 1 else "data/sample_data.csv"
    run_pipeline(csv_file)
