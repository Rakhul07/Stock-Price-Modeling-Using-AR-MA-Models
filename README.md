# Stock Price Modeling Using AR, MA & ARMA (Python)

End-to-end, reproducible time-series modeling pipeline for stock prices using:

- **AR (Autoregressive)** models
- **MA (Moving Average)** models
- **ARMA (Autoregressive Moving Average)** models

The pipeline is implemented in `stock_price_ar_ma_arma_pipeline.py` and is designed to run **without modification** in two modes:

1. **Default mode**: uses an in-script sample dataset (15 daily prices).
2. **External mode**: loads your own CSV (local file path or Google Colab upload).

> Educational project for financial time-series modeling. Not investment advice.

---

## What the script does

1. **Preprocessing**
   - Parses the date column to `datetime`
   - Sorts by time and sets date as the index
   - Uses only the selected price column for modeling
   - Plots the raw price series

2. **Stationarity check (ADF)**
   - Runs the **Augmented Dickey–Fuller (ADF)** test
   - Prints test statistic + p-value + critical values
   - Applies **first-order differencing only if required** (based on p-value)

3. **Lag selection (no brute-force)**
   - Plots **ACF** and **PACF**
   - Suggests reasonable **p** and **q** using a simple significance threshold rule

4. **Model training (statsmodels)**
   - Fits:
     - AR model (ARIMA `(p,0,0)`)
     - MA model (ARIMA `(0,0,q)`)
     - ARMA model (ARIMA `(p,0,q)`)

5. **Model evaluation**
   - Prints **AIC** and **BIC** for each model
   - Picks the “best” model by lowest AIC (tie-broken by BIC)
   - Plots residuals + residual histogram
   - Residual autocorrelation check via **Ljung–Box**

6. **Forecasting**
   - Forecasts the next **5** time steps using the best model (configurable)
   - Plots forecast vs. historical prices

---

## Requirements

Python 3.x with:

```bash
pip install pandas numpy matplotlib statsmodels
```

Only these libraries are used (as required): **pandas**, **numpy**, **matplotlib**, **statsmodels**.

---

## Quickstart (local)

### 1) Run with built-in sample dataset

```bash
python stock_price_ar_ma_arma_pipeline.py
```

### 2) Run with an external CSV (recommended)

This repo includes a ready-to-use sample file: `sample_stock_prices.csv`.

```bash
python stock_price_ar_ma_arma_pipeline.py --csv sample_stock_prices.csv
```

If your column names differ, pass them explicitly:

```bash
python stock_price_ar_ma_arma_pipeline.py --csv your_data.csv --date-col Date --price-col Close
```

---

## CSV format (external mode)

Your CSV must include **at least**:

- a **date/time column** (e.g., `Date`, `timestamp`, `Datetime`)
- a **price column** (e.g., `Close`, `Adj Close`, `Price`)

Example:

```csv
Date,Close
2023-01-01,150
2023-01-02,152
...
```

Notes:

- Rows are sorted by time.
- If there are duplicate timestamps, the script keeps the last value.
- Non-numeric prices and unparsable dates are dropped.

---

## Command-line options

```bash
python stock_price_ar_ma_arma_pipeline.py --help
```

Common options:

- `--csv PATH` : external CSV file path
- `--date-col NAME` : date column name (if inference fails)
- `--price-col NAME` : price column name (if inference fails)
- `--steps N` : forecast horizon (default: 5)
- `--adf-alpha 0.05` : significance level for ADF test
- `--max-lags N` : max lags shown in ACF/PACF (default chosen from sample size)
- `--max-order N` : cap for suggested p and q (default: 5)

---

## Google Colab usage (upload support)

1. Upload the script (and optionally your CSV) using the Colab file picker:

```python
from google.colab import files
files.upload()  # upload: stock_price_ar_ma_arma_pipeline.py (+ optional CSV)
```

2. Run using the built-in sample dataset:

```bash
!python stock_price_ar_ma_arma_pipeline.py
```

3. Or let the script prompt you to upload a CSV:

```bash
!python stock_price_ar_ma_arma_pipeline.py --use-colab-upload
```

4. Or run directly on an uploaded CSV by filename:

```bash
!python stock_price_ar_ma_arma_pipeline.py --csv your_data.csv --date-col Date --price-col Close
```

---

## Output you should expect

- Printed interpretation at each stage:
  - ADF results and whether differencing is applied
  - Suggested `p` and `q` from ACF/PACF
  - AIC/BIC table and selected best model
  - Residual diagnostics + Ljung–Box p-value
  - Forecast values for the next steps
- Plots displayed inline (in notebooks) or in a local GUI window (desktop Python):
  - Raw series
  - Differenced series (if used)
  - ACF and PACF
  - Residual plots
  - Forecast vs historical

---

## Notes / limitations

- Very small datasets (like the built-in sample) can make stationarity tests and lag selection noisy.
- For real stock series, consider modeling **log-returns** or using more data (this script follows the assignment requirement: first-difference only if ADF suggests non-stationarity).

