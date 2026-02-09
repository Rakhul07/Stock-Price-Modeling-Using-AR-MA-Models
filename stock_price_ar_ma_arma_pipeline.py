"""
Stock Price Modeling Using AR, MA, and ARMA Models
=================================================

This script builds a complete, reproducible pipeline for modeling stock prices
using:
  - Autoregressive (AR) models
  - Moving Average (MA) models
  - Autoregressive Moving Average (ARMA) models

It supports two modes:
1) Default mode (no file provided): uses the built-in sample dataset.
2) External mode: loads a user-provided CSV (via path or Google Colab upload).

Dependencies (only):
  pandas, numpy, matplotlib, statsmodels
"""

from __future__ import annotations

import argparse
import inspect
import sys
import warnings
from typing import Optional, Tuple

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

def _patch_pandas_deprecate_kwarg_for_statsmodels() -> None:
    """
    Compatibility shim:
    - pandas 3.0 made `pandas.util._decorators.deprecate_kwarg` require a first
      positional `klass` argument.
    - Some statsmodels versions still call it with the older signature.

    This patch keeps the project reproducible on environments that have pandas
    3.x but an older statsmodels build.
    """
    try:
        from pandas.util import _decorators

        sig = inspect.signature(_decorators.deprecate_kwarg)
        params = list(sig.parameters.keys())
        if params and params[0] == "klass":
            original = _decorators.deprecate_kwarg

            def _compat_deprecate_kwarg(old_arg_name, new_arg_name, mapping=None, stacklevel=2):
                return original(
                    FutureWarning,
                    old_arg_name,
                    new_arg_name,
                    mapping=mapping,
                    stacklevel=stacklevel,
                )

            _decorators.deprecate_kwarg = _compat_deprecate_kwarg
    except Exception:
        # If anything changes upstream, do not fail the pipeline here.
        pass


_patch_pandas_deprecate_kwarg_for_statsmodels()

from statsmodels.graphics.tsaplots import plot_acf, plot_pacf  # noqa: E402
from statsmodels.stats.diagnostic import acorr_ljungbox  # noqa: E402
from statsmodels.tsa.arima.model import ARIMA  # noqa: E402
from statsmodels.tsa.stattools import acf, adfuller, pacf  # noqa: E402


def _enable_inline_plots_if_ipython() -> None:
    """Best-effort inline plots when running in notebooks/Colab."""
    try:
        from IPython import get_ipython  # type: ignore

        ip = get_ipython()
        if ip is not None:
            ip.run_line_magic("matplotlib", "inline")
    except Exception:
        pass


def _is_colab() -> bool:
    try:
        import google.colab  # type: ignore  # noqa: F401

        return True
    except Exception:
        return False


def make_sample_df() -> pd.DataFrame:
    data = [
        ("2023-01-01", 150),
        ("2023-01-02", 152),
        ("2023-01-03", 151),
        ("2023-01-04", 153),
        ("2023-01-05", 155),
        ("2023-01-06", 154),
        ("2023-01-07", 156),
        ("2023-01-08", 158),
        ("2023-01-09", 157),
        ("2023-01-10", 159),
        ("2023-01-11", 160),
        ("2023-01-12", 162),
        ("2023-01-13", 161),
        ("2023-01-14", 163),
        ("2023-01-15", 165),
    ]
    df = pd.DataFrame(data, columns=["Date", "Close"])
    return df


def _infer_date_column(df: pd.DataFrame) -> Optional[str]:
    candidates = [
        "date",
        "datetime",
        "timestamp",
        "time",
        "ds",
        "Date",
        "Datetime",
        "Timestamp",
    ]
    for c in candidates:
        if c in df.columns:
            return c

    # Fallback: try first column if it can be parsed as datetime.
    if len(df.columns) >= 1:
        first = df.columns[0]
        parsed = pd.to_datetime(df[first], errors="coerce")
        if parsed.notna().mean() >= 0.8:
            return first
    return None


def _infer_price_column(df: pd.DataFrame) -> Optional[str]:
    candidates = [
        "close",
        "adj close",
        "adj_close",
        "price",
        "last",
        "Close",
        "Adj Close",
        "Price",
        "Last",
    ]
    normalized = {c.lower(): c for c in df.columns}
    for c in candidates:
        if c.lower() in normalized:
            return normalized[c.lower()]

    # Fallback: try numeric-looking columns and pick the first.
    numeric_cols = []
    for c in df.columns:
        as_num = pd.to_numeric(df[c], errors="coerce")
        if as_num.notna().mean() >= 0.8:
            numeric_cols.append(c)
    if numeric_cols:
        return numeric_cols[0]
    return None


def load_dataframe(
    csv_path: Optional[str],
    *,
    date_col: Optional[str],
    price_col: Optional[str],
    use_colab_upload: bool,
) -> Tuple[pd.DataFrame, str, str, str]:
    """
    Returns (df, date_col, price_col, mode_description).
    """
    if csv_path:
        df = pd.read_csv(csv_path)
        mode = f"external CSV (path): {csv_path}"
    elif use_colab_upload and _is_colab():
        from google.colab import files  # type: ignore

        uploaded = files.upload()
        if not uploaded:
            raise RuntimeError("No file uploaded. Re-run and upload a CSV file.")
        uploaded_name = next(iter(uploaded.keys()))
        df = pd.read_csv(uploaded_name)
        mode = f"external CSV (Colab upload): {uploaded_name}"
    else:
        df = make_sample_df()
        mode = "built-in sample dataset"

    if date_col is None:
        date_col = _infer_date_column(df)
    if price_col is None:
        price_col = _infer_price_column(df)

    if date_col is None or price_col is None:
        raise ValueError(
            "Could not infer `date_col` and/or `price_col`.\n"
            f"Columns found: {list(df.columns)}\n"
            "Provide them explicitly via --date-col and --price-col."
        )

    return df, date_col, price_col, mode


def preprocess_to_series(df: pd.DataFrame, *, date_col: str, price_col: str) -> pd.Series:
    df = df.copy()

    df[date_col] = pd.to_datetime(df[date_col], errors="coerce")
    df[price_col] = pd.to_numeric(df[price_col], errors="coerce")
    df = df.dropna(subset=[date_col, price_col])

    df = df.sort_values(date_col).set_index(date_col)

    # Keep the last value if there are duplicate timestamps.
    if df.index.has_duplicates:
        df = df[~df.index.duplicated(keep="last")]

    series = df[price_col].astype(float)
    series.name = price_col

    if len(series) < 8:
        raise ValueError(
            f"Need more data points for AR/MA/ARMA modeling. Got {len(series)} rows after cleaning."
        )

    return series


def plot_series(series: pd.Series, *, title: str) -> None:
    plt.figure(figsize=(10, 4))
    plt.plot(series.index, series.values, linewidth=2)
    plt.title(title)
    plt.xlabel("Date")
    plt.ylabel(series.name)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.show()


def adf_test(series: pd.Series, *, alpha: float) -> Tuple[float, float]:
    result = adfuller(series.dropna().values, autolag="AIC")
    test_stat, p_value, used_lag, n_obs, critical_values, _icbest = result

    print("ADF Stationarity Test")
    print(f"- Test statistic: {test_stat:.4f}")
    print(f"- p-value       : {p_value:.4f}")
    print(f"- # lags used   : {used_lag}")
    print(f"- # observations: {n_obs}")
    print("- Critical values:")
    for k, v in critical_values.items():
        print(f"  - {k}: {v:.4f}")
    if p_value <= alpha:
        print(f"Result: p <= {alpha} -> reject unit-root hypothesis -> series is likely stationary.\n")
    else:
        print(f"Result: p > {alpha} -> cannot reject unit-root hypothesis -> series is likely non-stationary.\n")

    return float(test_stat), float(p_value)


def make_stationary(series: pd.Series, *, alpha: float) -> Tuple[pd.Series, int]:
    _stat, p = adf_test(series, alpha=alpha)
    if p <= alpha:
        return series, 0

    print("Applying first-order differencing to achieve stationarity (only because ADF suggests non-stationarity).")
    diff = series.diff().dropna()
    diff.name = f"{series.name}_diff1"

    _stat2, p2 = adf_test(diff, alpha=alpha)
    if p2 > alpha:
        print(
            "Note: The differenced series is still flagged as non-stationary by ADF at this alpha.\n"
            "We proceed with first differences (as required), but consider more data or alternative transforms.\n"
        )
    return diff, 1


def choose_lag_limits(n: int, user_max_lags: Optional[int]) -> int:
    if user_max_lags is not None:
        return max(1, int(user_max_lags))
    # Rule-of-thumb: don't use too many lags relative to sample size.
    return max(1, min(20, (n // 2) - 1))


def plot_acf_pacf_panels(series: pd.Series, *, max_lags: int) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    plot_acf(series.values, lags=max_lags, ax=axes[0])
    plot_pacf(series.values, lags=max_lags, ax=axes[1], method="ywm")
    axes[0].set_title("ACF (for MA(q) intuition)")
    axes[1].set_title("PACF (for AR(p) intuition)")
    plt.tight_layout()
    plt.show()


def suggest_p_q_from_acf_pacf(
    series: pd.Series,
    *,
    max_lags: int,
    max_order: int,
) -> Tuple[int, int]:
    """
    Choose reasonable AR(p) and MA(q) orders without brute-force:
      - AR(p): look for significant PACF spikes; pick the last significant lag (capped).
      - MA(q): look for significant ACF spikes; pick the last significant lag (capped).
    """
    n = len(series)
    if n < 8:
        return 1, 1

    conf = 1.96 / np.sqrt(n)  # approx 95% CI for (P)ACF under white-noise
    acf_vals = acf(series.values, nlags=max_lags, fft=False)
    pacf_vals = pacf(series.values, nlags=max_lags, method="ywm")

    sig_acf = np.where(np.abs(acf_vals[1:]) > conf)[0] + 1
    sig_pacf = np.where(np.abs(pacf_vals[1:]) > conf)[0] + 1

    q = int(sig_acf.max()) if sig_acf.size else 1
    p = int(sig_pacf.max()) if sig_pacf.size else 1

    # Prevent overly-large orders relative to data size.
    max_order = max(1, min(int(max_order), max_lags, max(1, n // 3)))
    p = max(1, min(p, max_order))
    q = max(1, min(q, max_order))

    print("Lag selection (no brute-force):")
    print(
        "- AR(p) is suggested by the PACF cut-off: choose p as the last lag with a statistically significant PACF spike."
    )
    print(
        "- MA(q) is suggested by the ACF cut-off: choose q as the last lag with a statistically significant ACF spike."
    )
    print(f"- Significance threshold used: +/-{conf:.3f} (~ 1.96/sqrt(N), N={n})")
    print(f"- Suggested p (AR order): {p}")
    print(f"- Suggested q (MA order): {q}\n")

    return p, q


def fit_models(series: pd.Series, *, p: int, q: int):
    """
    Fit AR, MA, and ARMA models (all with d=0 because we manually difference if needed).
    """
    warnings.filterwarnings("ignore", category=UserWarning)
    warnings.filterwarnings("ignore", category=RuntimeWarning)

    specs = [
        ("AR", (p, 0, 0)),
        ("MA", (0, 0, q)),
        ("ARMA", (p, 0, q)),
    ]

    results = {}
    for name, order in specs:
        print(f"Training {name} model with ARIMA order={order} ...")
        try:
            model = ARIMA(series.values, order=order)
            res = model.fit()
            results[name] = (order, res)
            print(f"- Done. AIC={res.aic:.2f}, BIC={res.bic:.2f}\n")
        except Exception as exc:
            print(f"- Failed to fit {name} with order={order}: {exc}\n")

    if len(results) != 3:
        raise RuntimeError(
            "One or more models failed to fit. Try reducing p/q or providing more data."
        )

    return results


def pick_best_model(results) -> str:
    rows = []
    for name, (order, res) in results.items():
        rows.append(
            {
                "Model": name,
                "Order": str(order),
                "AIC": float(res.aic),
                "BIC": float(res.bic),
            }
        )
    metrics = pd.DataFrame(rows).sort_values(["AIC", "BIC"]).reset_index(drop=True)
    print("Model comparison (lower is better):")
    print(metrics.to_string(index=False))
    print()
    best_name = str(metrics.loc[0, "Model"])
    print(f"Best model by information criteria: {best_name} (min AIC, tie-broken by BIC)\n")
    return best_name


def residual_diagnostics(residuals: np.ndarray, *, max_lags: int) -> None:
    resid = pd.Series(residuals).dropna()
    print("Residual diagnostics:")
    print(f"- Residual mean: {resid.mean():.6f} (should be near 0)")
    print(f"- Residual std : {resid.std(ddof=1):.6f}\n")

    plt.figure(figsize=(10, 3.5))
    plt.plot(resid.values, linewidth=1.5)
    plt.title("Residuals (time order)")
    plt.xlabel("t")
    plt.ylabel("Residual")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.show()

    plt.figure(figsize=(10, 3.5))
    plt.hist(resid.values, bins=20, edgecolor="black", alpha=0.8)
    plt.title("Residual distribution (histogram)")
    plt.xlabel("Residual")
    plt.ylabel("Count")
    plt.grid(True, alpha=0.2)
    plt.tight_layout()
    plt.show()

    plot_acf(resid.values, lags=max_lags)
    plt.title("ACF of residuals (should show no strong autocorrelation)")
    plt.tight_layout()
    plt.show()

    lags = list(range(1, max_lags + 1))
    lb = acorr_ljungbox(resid.values, lags=lags, return_df=True)
    print("Ljung-Box test for residual autocorrelation (H0: no autocorrelation):")
    # Show a compact view.
    tail = lb.tail(min(5, len(lb)))
    print(tail.to_string())
    last_p = float(lb["lb_pvalue"].iloc[-1])
    if last_p > 0.05:
        print(
            f"Result: p-value at lag {lags[-1]} is {last_p:.4f} -> residual autocorrelation not detected (good).\n"
        )
    else:
        print(
            f"Result: p-value at lag {lags[-1]} is {last_p:.4f} -> residual autocorrelation detected.\n"
            "Consider adjusting p/q or using more data.\n"
        )


def _infer_or_fallback_freq(index: pd.DatetimeIndex) -> Optional[str]:
    if len(index) < 3:
        return None
    freq = pd.infer_freq(index)
    return freq


def make_forecast_index(history_index: pd.DatetimeIndex, *, steps: int) -> pd.DatetimeIndex:
    freq = _infer_or_fallback_freq(history_index)
    if freq is not None:
        return pd.date_range(start=history_index[-1], periods=steps + 1, freq=freq)[1:]

    # Fallback: use median time delta.
    deltas = np.diff(history_index.values).astype("timedelta64[ns]")
    if len(deltas) == 0:
        delta = np.timedelta64(1, "D")
    else:
        delta = np.median(deltas)
        if delta <= np.timedelta64(0, "ns"):
            delta = np.timedelta64(1, "D")
    return pd.DatetimeIndex([history_index[-1] + (i + 1) * delta for i in range(steps)])


def forecast_next_steps(
    best_result,
    *,
    steps: int,
    history_prices: pd.Series,
    differencing_order: int,
) -> pd.Series:
    # get_forecast returns an object; predicted_mean is array-like
    fc = best_result.get_forecast(steps=steps)
    mean = np.asarray(fc.predicted_mean, dtype=float)

    forecast_index = make_forecast_index(history_prices.index, steps=steps)
    if differencing_order == 0:
        return pd.Series(mean, index=forecast_index, name="Forecast")

    last_price = float(history_prices.iloc[-1])
    level_forecast = last_price + np.cumsum(mean)
    return pd.Series(level_forecast, index=forecast_index, name="Forecast")


def plot_forecast(history_prices: pd.Series, forecast: pd.Series, *, title: str) -> None:
    plt.figure(figsize=(10, 4))
    plt.plot(history_prices.index, history_prices.values, label="Historical", linewidth=2)
    plt.plot(forecast.index, forecast.values, label="Forecast (next steps)", linewidth=2, marker="o")
    plt.title(title)
    plt.xlabel("Date")
    plt.ylabel(history_prices.name)
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.show()


def run_pipeline(
    *,
    csv_path: Optional[str],
    date_col: Optional[str],
    price_col: Optional[str],
    use_colab_upload: bool,
    forecast_steps: int,
    adf_alpha: float,
    max_lags: Optional[int],
    max_order: int,
) -> None:
    _enable_inline_plots_if_ipython()

    df, date_col_final, price_col_final, mode = load_dataframe(
        csv_path, date_col=date_col, price_col=price_col, use_colab_upload=use_colab_upload
    )
    print("==============================================")
    print("Stock Price Modeling Using AR / MA / ARMA")
    print("==============================================")
    print(f"Data source: {mode}")
    print(f"Using date column : {date_col_final}")
    print(f"Using price column: {price_col_final}\n")

    prices = preprocess_to_series(df, date_col=date_col_final, price_col=price_col_final)
    print(f"Rows after cleaning: {len(prices)}")
    print(f"Date range        : {prices.index.min().date()} -> {prices.index.max().date()}\n")

    # 1) Plot raw series
    plot_series(prices, title="Raw stock price time series")

    # 2) Stationarity check and differencing if needed
    stationary_series, d = make_stationary(prices, alpha=adf_alpha)
    if d == 1:
        plot_series(stationary_series, title="Differenced series used for modeling")

    # 3) Lag selection using ACF/PACF (no brute force)
    lag_limit = choose_lag_limits(len(stationary_series), max_lags)
    plot_acf_pacf_panels(stationary_series, max_lags=lag_limit)
    p, q = suggest_p_q_from_acf_pacf(stationary_series, max_lags=lag_limit, max_order=max_order)

    # 4) Train AR, MA, ARMA
    fitted = fit_models(stationary_series, p=p, q=q)

    # 5) Evaluate and diagnostics
    best_name = pick_best_model(fitted)
    best_order, best_res = fitted[best_name]

    diag_lags = max(1, min(lag_limit, (len(stationary_series) // 2) - 1))
    residual_diagnostics(best_res.resid, max_lags=diag_lags)

    # 6) Forecast next steps using best model (convert back to level if differenced)
    forecast = forecast_next_steps(
        best_res,
        steps=forecast_steps,
        history_prices=prices,
        differencing_order=d,
    )
    print("Forecast (next steps):")
    print(pd.DataFrame({"Forecast": forecast}).to_string())
    print()

    plot_forecast(prices, forecast, title=f"Best model forecast ({best_name}, order={best_order})")


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="AR / MA / ARMA pipeline for stock price time series.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--csv", type=str, default=None, help="Path to an external CSV file.")
    parser.add_argument("--date-col", type=str, default=None, help="Name of the date column in the CSV.")
    parser.add_argument("--price-col", type=str, default=None, help="Name of the price column (e.g., Close).")
    parser.add_argument(
        "--use-colab-upload",
        action="store_true",
        help="If running in Google Colab and --csv is not provided, prompt for a CSV upload.",
    )
    parser.add_argument("--steps", type=int, default=5, help="Number of steps to forecast.")
    parser.add_argument("--adf-alpha", type=float, default=0.05, help="Significance level for ADF test.")
    parser.add_argument("--max-lags", type=int, default=None, help="Max lags for ACF/PACF plots.")
    parser.add_argument(
        "--max-order",
        type=int,
        default=5,
        help="Cap for suggested p and q to avoid overfitting.",
    )
    return parser


def main(argv: Optional[list[str]] = None) -> None:
    parser = _build_arg_parser()
    args, _unknown = parser.parse_known_args(argv)

    run_pipeline(
        csv_path=args.csv,
        date_col=args.date_col,
        price_col=args.price_col,
        use_colab_upload=bool(args.use_colab_upload),
        forecast_steps=int(args.steps),
        adf_alpha=float(args.adf_alpha),
        max_lags=args.max_lags,
        max_order=int(args.max_order),
    )


if __name__ == "__main__":
    main()
