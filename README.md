# 📈 Stock Backtesting System

Advanced Python backtesting system with Telegram integration, designed for Google Colab.

---

## ✨ Features

| Feature | Details |
|---|---|
| **Strategy** | Moving Average Crossover (configurable periods) |
| **Sharpe Ratio** | Risk-adjusted return metric |
| **Max Drawdown** | Worst peak-to-trough decline |
| **CAGR** | Compound Annual Growth Rate |
| **Calmar Ratio** | CAGR ÷ Max Drawdown |
| **Win Rate** | % of profitable trades |
| **Profit Factor** | Gross profit ÷ Gross loss |
| **Walk-Forward Test** | Rolling train/test windows |
| **Telegram Alerts** | Text summary + 4-panel chart image |
| **Colab Ready** | Works on CPU/GPU/TPU |

---

## 📁 Project Structure

```
stock_backtester/
├── backtester.py          ← Main script (all logic)
├── Backtest_Colab.ipynb   ← Google Colab notebook
├── README.md              ← This file
└── data/
    └── sample_data.csv    ← Example OHLCV CSV
```

---

## 🚀 Quick Start

### Option A – Local (Python 3.8+)

```bash
# 1. Install dependencies
pip install pandas numpy matplotlib requests

# 2. Set Telegram credentials
export TELEGRAM_BOT_TOKEN="your_token"
export TELEGRAM_CHAT_ID="your_chat_id"

# 3. Run with your CSV
python backtester.py data/sample_data.csv
```

### Option B – Google Colab

1. Open `Backtest_Colab.ipynb` in [Google Colab](https://colab.research.google.com)
2. Run cells in order (Step 1 → Step 6)
3. Upload your CSV when prompted
4. Results appear in the notebook **and** are pushed to Telegram

---

## 📄 CSV Format

Your CSV must include these columns (names are case-insensitive):

| Column | Required | Example |
|---|---|---|
| `date` | ✅ | `2023-01-15` |
| `open` | ✅ | `150.25` |
| `high` | ✅ | `152.00` |
| `low` | ✅ | `149.10` |
| `close` | ✅ | `151.30` |
| `volume` | optional | `28500000` |

Any extra columns are ignored. Date formats like `YYYY-MM-DD`, `MM/DD/YYYY`, or Unix timestamps are all supported automatically.

---

## ⚙️ Configuration

Edit the `CONFIG` dict in `backtester.py`:

```python
CONFIG = {
    "TELEGRAM_BOT_TOKEN": "...",   # your bot token
    "TELEGRAM_CHAT_ID":   "...",   # your chat ID

    "SHORT_WINDOW": 20,            # fast MA (days)
    "LONG_WINDOW":  50,            # slow MA (days)
    "INITIAL_CAPITAL": 10_000,     # starting capital ($)

    "WF_TRAIN_MONTHS": 12,         # walk-forward training window
    "WF_TEST_MONTHS":  3,          # walk-forward test window

    "RISK_FREE_RATE": 0.02,        # for Sharpe calculation (2% annually)
}
```

---

## 📊 Telegram Output

You will receive **two messages** per run:

1. **Text summary** with all metrics and emojis
2. **Chart image** with 4 panels:
   - Price + MA lines + Buy/Sell markers
   - Equity curve
   - Drawdown (%)
   - Walk-forward returns per window

---

## 🤖 Telegram Bot Setup

1. Message `@BotFather` on Telegram → `/newbot`
2. Copy the **Bot Token**
3. Start a chat with your bot, then visit:
   `https://api.telegram.org/bot<TOKEN>/getUpdates`
4. Copy your **Chat ID** from the response
5. Set both values in `CONFIG` or as environment variables

---

## 📦 Dependencies

```
pandas>=1.5
numpy>=1.23
matplotlib>=3.6
requests>=2.28
```

Install all at once:
```bash
pip install pandas numpy matplotlib requests
```

---

## 🔁 Walk-Forward Testing

The walk-forward test simulates realistic out-of-sample performance:

- **Train window**: 12 months (default) – strategy is applied on data it "knows"
- **Test window**: 3 months (default) – performance measured on unseen data
- The window rolls forward by one test period at a time
- Results show each window's return, Sharpe, and drawdown

This prevents overfitting and gives a realistic estimate of live performance.

---

## 💡 Tips

- For **more signals**: reduce `SHORT_WINDOW` and `LONG_WINDOW`
- For **fewer, higher-quality signals**: increase both windows
- For **daily crypto data**: same CSV format works, just use daily OHLCV
- GPU/TPU in Colab: available but not required (pandas/numpy use CPU)
