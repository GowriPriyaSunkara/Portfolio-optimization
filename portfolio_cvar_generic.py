#!/usr/bin/env python3
"""Create a standalone HTML report for the 2027 portfolio research watchlist.

Python 3.10+. Install with:
    python -m pip install numpy pandas scipy xgboost scikit-learn yfinance plotly pandas-market-calendars tzdata

For an existing Python 3.9 environment with the other dependencies installed:
    python -m pip install "pandas-market-calendars==5.1.3" "scikit-learn==1.5.2"

Run with your own Yahoo Finance symbols:
    python portfolio_xgboost_cvar_generic.py --tickers TICKER1 TICKER2 TICKER3
    python portfolio_xgboost_cvar_generic.py --tickers-file watchlist.txt --as-of 2026-12-24

The HTML includes its chart library and can be opened offline. Yahoo Finance
access is needed to generate the report. No orders are submitted.
"""

import argparse
import re
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from html import escape
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import pandas_market_calendars as mcal
import plotly.graph_objects as go
import yfinance as yf
from scipy.optimize import linprog
from scipy.sparse import csr_matrix, eye, hstack, vstack
from xgboost import XGBRegressor


START_DATE = "2018-01-01"
CUTOFF = date(2026, 12, 31)
REPORT_MONTHS = pd.period_range("2027-01", "2027-12", freq="M")
SEED = 42
HISTORY_WINDOW = 6
MIN_TRAIN_MONTHS = 12
MIN_VALIDATION_MONTHS = 6
VALIDATION_MONTHS = 15
PEER_COUNT = 5
CVAR_LEVEL = 0.95
MAX_WEIGHT = 0.45
MAX_PROXY_WEIGHT = 0.05
MIN_DAILY_PAIRS = 8
DAILY_PEER_LOOKBACK = 90
BOOTSTRAP_BLOCK = 3
LOG_RETURN_BOUNDS = (-1.5, 1.25)


@dataclass
class MarketData:
    sessions: pd.DatetimeIndex
    as_of: pd.Timestamp
    quote_date: pd.Timestamp
    last_full_month: pd.Period
    returns: pd.DataFrame
    daily_returns: pd.DataFrame
    quote: pd.Series
    base: pd.Series
    observed_log_return: pd.Series


@dataclass
class MonthlyModel:
    estimator: XGBRegressor
    peers: list[str]
    residuals: pd.Series
    training_rows: int
    rmse: float
    baseline_rmse: float
    bounds: tuple[float, float]


@dataclass
class PeerModel:
    peers: list[str]
    beta: float
    daily_residuals: np.ndarray
    calibration_days: int


def strict_month_end_prices(prices, sessions, as_of):
    session_dates = pd.Series(sessions, index=sessions.to_period("M"))
    month_ends = session_dates.groupby(level=0).last()
    month_ends = month_ends[month_ends <= as_of]
    closes = prices.reindex(pd.DatetimeIndex(month_ends.to_numpy()))
    closes.index = month_ends.index
    return closes


def download_data(as_of, tickers):
    sessions = mcal.get_calendar("NYSE").schedule(
        start_date=START_DATE, end_date="2027-12-31"
    ).index
    historical_sessions = sessions[sessions <= as_of]
    quote_date = historical_sessions[-1]
    raw = yf.download(
        list(tickers), start=START_DATE,
        end=(as_of + pd.Timedelta(days=1)).date().isoformat(),
        interval="1d", auto_adjust=False, group_by="column",
        threads=True, progress=False, timeout=30,
    )
    if raw is None or raw.empty:
        raise RuntimeError("Yahoo Finance returned no prices. Check the connection and retry.")
    if raw.columns.nlevels == 1 and len(tickers) == 1:
        raw.columns = pd.MultiIndex.from_product([raw.columns, tickers])
    if raw.columns.nlevels != 2 or not {"Close", "Adj Close"}.issubset(
        raw.columns.get_level_values(0)
    ):
        raise RuntimeError("Yahoo Finance did not return both Close and Adj Close columns.")

    raw.index = pd.DatetimeIndex(raw.index).tz_localize(None).normalize()
    raw = raw.loc[~raw.index.duplicated(keep="last")]
    adjusted = raw["Adj Close"].reindex(index=historical_sessions, columns=tickers)
    adjusted = adjusted.where(adjusted > 0)
    quotes = raw["Close"].reindex(index=historical_sessions, columns=tickers)
    quote = quotes.iloc[-1].where(quotes.iloc[-1] > 0)
    quote = quote.where(adjusted.iloc[-1].notna())
    month_end = strict_month_end_prices(adjusted, sessions, as_of)
    if month_end.empty:
        raise RuntimeError("No completed month was found before the requested cutoff.")
    log_adjusted = np.log(adjusted)
    log_month_end = np.log(month_end)
    observed_log_return = (log_adjusted.iloc[-1] - log_month_end.iloc[-1]).fillna(0.0)
    base = quote * np.exp(-observed_log_return)
    return MarketData(
        sessions, as_of, quote_date, month_end.index[-1], log_month_end.diff(),
        log_adjusted.diff(), quote, base, observed_log_return,
    )


def correlation_results(returns, min_periods):
    # Pairwise Pearson correlations on overlapping finite log returns.
    present = returns.notna().astype(int)
    overlap = present.T @ present
    matrix = returns.corr(min_periods=min_periods)
    return matrix, overlap


def ranked_peers(matrix, target, candidates, absolute=True):
    scores = matrix.loc[target].reindex([peer for peer in candidates if peer != target]).dropna()
    if absolute:
        scores = scores.sort_values(key=lambda values: values.abs(), ascending=False, kind="stable")
    else:
        scores = scores[scores > 0].sort_values(ascending=False, kind="stable")
    return scores.index.tolist()


def lagged_windows(returns):
    padded = np.pad(returns, ((HISTORY_WINDOW, 0), (0, 0)), constant_values=np.nan)
    windows = np.lib.stride_tricks.sliding_window_view(padded, HISTORY_WINDOW, axis=0)
    return windows[: len(returns)].transpose(0, 2, 1)


def features(windows, target, peers, positions):
    own = windows[:, :, positions[target]]
    columns = [
        own[:, -1], own[:, -2], own[:, -3],
        own[:, -3:].mean(axis=1), own.std(axis=1, ddof=1),
    ]
    for peer in peers:
        history = windows[:, :, positions[peer]]
        columns.extend((history[:, -1], history[:, -3:].mean(axis=1)))
    return np.column_stack(columns)


def new_regressor():
    return XGBRegressor(
        objective="reg:squarederror", n_estimators=160, max_depth=2,
        learning_rate=0.04, min_child_weight=3, subsample=0.85,
        colsample_bytree=0.85, reg_lambda=2.0, tree_method="hist",
        n_jobs=2, random_state=SEED, verbosity=0,
    )


def fit_models(market):
    returns = market.returns
    values = returns.to_numpy(dtype=float)
    windows = lagged_windows(values)
    positions = {ticker: index for index, ticker in enumerate(returns.columns)}
    available = {}
    for ticker in returns.columns:
        valid = returns[ticker].notna().to_numpy() & np.isfinite(
            windows[:, -3:, positions[ticker]]
        ).all(axis=1)
        available[ticker] = np.flatnonzero(valid)

    eligible = [
        ticker for ticker in returns.columns
        if pd.notna(market.quote[ticker])
        and np.isfinite(values[-3:, positions[ticker]]).all()
        and len(available[ticker]) >= MIN_TRAIN_MONTHS + MIN_VALIDATION_MONTHS
    ]
    models = {}
    for ticker in eligible:
        usable = available[ticker]
        validation = usable[MIN_TRAIN_MONTHS:][-VALIDATION_MONTHS:]
        residuals = pd.Series(index=returns.index[validation], dtype=float, name=ticker)
        for test in np.array_split(validation, 3):
            train = usable[usable < test[0]]
            correlations = returns.iloc[:test[0]].corr(min_periods=MIN_TRAIN_MONTHS)
            peers = ranked_peers(correlations, ticker, eligible)[:PEER_COUNT]
            model = new_regressor()
            design = features(windows, ticker, peers, positions)
            actual = values[:, positions[ticker]]
            model.fit(design[train], actual[train])
            residuals.loc[returns.index[test]] = actual[test] - model.predict(design[test])

        final_correlation = returns.corr(min_periods=MIN_TRAIN_MONTHS)
        peers = ranked_peers(final_correlation, ticker, eligible)[:PEER_COUNT]
        model = new_regressor()
        train_response = values[usable, positions[ticker]]
        model.fit(features(windows[usable], ticker, peers, positions), train_response)
        scale = train_response.std()
        low, high = np.quantile(train_response, [0.01, 0.99])
        lower_bound = max(LOG_RETURN_BOUNDS[0], min(0.0, low - 0.5 * scale))
        upper_bound = min(LOG_RETURN_BOUNDS[1], max(0.0, high + 0.5 * scale))
        models[ticker] = MonthlyModel(
            model, peers, residuals, len(usable),
            float(np.sqrt(np.mean(residuals.to_numpy() ** 2))),
            float(np.sqrt(np.mean(values[validation, positions[ticker]] ** 2))),
            (lower_bound, upper_bound),
        )
    return models


def fit_peer_models(market, models, benchmark=None):
    recent = market.daily_returns.tail(DAILY_PEER_LOOKBACK)
    matrix = recent.corr(min_periods=MIN_DAILY_PAIRS)
    proxies = {}
    for ticker in recent.columns:
        if ticker in models or pd.isna(market.quote[ticker]) or not models:
            continue
        candidates = ranked_peers(matrix, ticker, models, absolute=False)
        peers = []
        for candidate in candidates:
            if len(recent[[ticker, *peers, candidate]].dropna()) >= MIN_DAILY_PAIRS:
                peers.append(candidate)
            if len(peers) == 3:
                break
        if not peers:
            # With very few observations, borrow a broad-market or pooled forecast.
            peers = [benchmark] if benchmark in models else list(models)
        paired = recent[[ticker, *peers]].dropna()
        if len(paired) < MIN_DAILY_PAIRS:
            own_daily = recent[ticker].dropna()
            own_errors = own_daily.to_numpy() - own_daily.mean()
            # Use a pooled standardized shock and a 3% daily scale floor
            # when the listing has too few days to estimate its own beta.
            pool = recent[list(models)]
            standardized = ((pool - pool.mean()) / pool.std().replace(0, np.nan)).stack()
            standard_shocks = standardized.to_numpy()
            standard_shocks = standard_shocks[np.isfinite(standard_shocks)]
            if len(standard_shocks) < MIN_DAILY_PAIRS:
                standard_shocks = np.array([-1.0, 0.0, 1.0])
            scale = max(float(own_daily.std()), 0.03) if len(own_daily) >= 2 else 0.03
            daily_errors = np.r_[own_errors, standard_shocks * scale]
            proxies[ticker] = PeerModel(peers, 1.0, daily_errors, len(paired))
            continue

        basket = paired[peers].mean(axis=1).to_numpy()
        own = paired[ticker].to_numpy()
        basket = basket - basket.mean()
        own = own - own.mean()
        variance = basket @ basket
        beta = float(np.clip((basket @ own) / variance, 0.0, 2.5)) if variance > 1e-12 else 1.0
        # Shrink a short-sample estimate toward unit exposure.
        beta = (len(paired) * beta + 20.0) / (len(paired) + 20.0)
        proxies[ticker] = PeerModel(peers, beta, own - beta * basket, len(paired))
    return proxies


def joint_bootstrap(models, paths, months, rng):
    residuals = pd.concat([model.residuals for model in models.values()], axis=1)
    residuals = residuals.reindex(pd.period_range(residuals.index.min(), residuals.index.max(), freq="M"))
    values = (residuals - residuals.mean()).to_numpy()
    complete = np.isfinite(values).all(axis=1)
    if complete.sum() >= MIN_VALIDATION_MONTHS:
        block_size = min(BOOTSTRAP_BLOCK, months, len(values))
        starts = np.array([], dtype=int)
        while block_size > 0:
            starts = np.flatnonzero(
                np.lib.stride_tricks.sliding_window_view(complete, block_size).all(axis=1)
            )
            if starts.size:
                break
            block_size -= 1
        block_starts = rng.choice(starts, size=(paths, (months + block_size - 1) // block_size))
        indices = (block_starts[:, :, None] + np.arange(block_size)).reshape(paths, -1)
        return values[indices[:, :months]], int(complete.sum()), block_size

    observed_rows = values[np.isfinite(values).any(axis=1)]
    blocks = observed_rows[rng.integers(len(observed_rows), size=(paths, months))].copy()
    for index in range(values.shape[1]):
        missing = ~np.isfinite(blocks[:, :, index])
        pool = values[np.isfinite(values[:, index]), index]
        blocks[:, :, index][missing] = rng.choice(pool, size=missing.sum())
    return blocks, int(complete.sum()), 0


def simulate(market, models, proxies, count):
    rng = np.random.default_rng(SEED)
    tickers = [ticker for ticker in market.returns.columns if ticker in models or ticker in proxies]
    positions = {ticker: index for index, ticker in enumerate(tickers)}
    history = market.returns[tickers].tail(HISTORY_WINDOW).to_numpy()
    histories = np.repeat(history[None, :, :], count + 1, axis=0)
    periods = pd.period_range(market.last_full_month + 1, REPORT_MONTHS[-1], freq="M")
    noise, shared_rows, block_size = joint_bootstrap(models, count, len(periods), rng)
    observed = market.observed_log_return[tickers].to_numpy()
    previous_price = np.broadcast_to(market.base[tickers].to_numpy(), (count + 1, len(tickers))).copy()
    all_returns, starts, ends = [], [], []
    session_months = market.sessions.to_period("M")

    for step, period in enumerate(periods):
        month_sessions = market.sessions[session_months == period]
        remaining = int((month_sessions > market.as_of).sum())
        fraction = remaining / len(month_sessions)
        simulated = np.zeros((count + 1, len(tickers)))
        for model_index, (ticker, model) in enumerate(models.items()):
            design = features(histories, ticker, model.peers, positions)
            predicted = model.estimator.predict(design).astype(float)
            predicted[1:] += noise[:, step, model_index]
            simulated[:, positions[ticker]] = np.clip(predicted, *model.bounds)

        for ticker, proxy in proxies.items():
            peer_columns = [positions[peer] for peer in proxy.peers]
            predicted = proxy.beta * simulated[:, peer_columns].mean(axis=1)
            shocks = rng.choice(proxy.daily_residuals, size=(count, len(month_sessions)))
            predicted[1:] += shocks.sum(axis=1)
            simulated[:, positions[ticker]] = np.clip(predicted, *LOG_RETURN_BOUNDS)

        if fraction < 1.0:
            simulated = observed + fraction * simulated

        if period in REPORT_MONTHS:
            starts.append(previous_price.copy())
        previous_price *= np.exp(simulated)
        if period in REPORT_MONTHS:
            all_returns.append(simulated)
            ends.append(previous_price.copy())
        histories = np.concatenate((histories[:, 1:, :], simulated[:, None, :]), axis=1)

    return (
        tickers, np.stack(all_returns, axis=1), np.stack(starts, axis=1),
        np.stack(ends, axis=1), shared_rows, block_size,
    )


def tranches(log_returns, price_start, price_end):
    """Point estimates, simulated price quantiles and research trade levels."""
    end05, end25, end50, end95 = np.quantile(price_end[1:], [0.05, 0.25, 0.50, 0.95])
    entry = min(price_start[0], end25)
    exit_target = max(price_end[0], end50)
    cushion = np.clip(1.25 * np.std(log_returns[1:]), 0.06, 0.25)
    stop = max(0.01 * entry, min(entry * (1.0 - cushion), end05))
    return {
        "Start price": price_start[0], "Forecast close": price_end[0],
        "Forecast return": np.expm1(log_returns[0]),
        "End price P05": end05, "End price P50": end50, "End price P95": end95,
        "Entry": entry, "Exit target": exit_target, "Stop": stop,
        "Reward / risk": (exit_target - entry) / (entry - stop),
        "P(positive return)": np.mean(log_returns[1:] > 0),
    }


def forecast_tables(requested_tickers, tickers, returns, starts, ends, models):
    annual, monthly = [], []
    positions = {ticker: index for index, ticker in enumerate(tickers)}
    for ticker in requested_tickers:
        method = "XGBoost" if ticker in models else "Peer-XGBoost" if ticker in positions else "Unavailable"
        yearly_row = {"Ticker": ticker, "Method": method}
        if ticker in positions:
            i = positions[ticker]
            yearly_row.update(tranches(returns[:, :, i].sum(axis=1), starts[:, 0, i], ends[:, -1, i]))
        annual.append(yearly_row)
        for month_index, period in enumerate(REPORT_MONTHS):
            row = {"Ticker": ticker, "Month": str(period), "Method": method}
            if ticker in positions:
                row.update(tranches(returns[:, month_index, i], starts[:, month_index, i], ends[:, month_index, i]))
            monthly.append(row)
    return pd.DataFrame(annual), pd.DataFrame(monthly)


def capped_equal_weight(caps):
    if caps.sum() < 1.0 - 1e-9:
        raise ValueError("The portfolio caps cannot support a fully invested portfolio.")
    lower, upper = 0.0, 1.0
    for _ in range(60):
        midpoint = (lower + upper) / 2.0
        if np.minimum(midpoint, caps).sum() < 1.0:
            lower = midpoint
        else:
            upper = midpoint
    return np.minimum(upper, caps)


def risk_stats(returns, level):
    losses = -returns
    threshold = float(np.quantile(losses, level, method="inverted_cdf"))
    shortfalls = np.maximum(losses - threshold, 0.0)
    return float(returns.mean()), threshold, threshold + float(shortfalls.mean()) / (1.0 - level)


def solve_cvar(returns, caps, level):
    """Rockafellar–Uryasev LP with one excess-loss variable per scenario."""
    scenarios, assets = returns.shape
    mean_returns = returns.mean(axis=0)
    comparison = capped_equal_weight(caps)
    minimum_return = float(mean_returns @ comparison)
    objective = np.r_[np.zeros(assets), 1.0, np.full(scenarios, 1.0 / (scenarios * (1.0 - level)))]
    loss_rows = hstack(
        (csr_matrix(-returns), csr_matrix(-np.ones((scenarios, 1))), -eye(scenarios)),
        format="csr",
    )
    mean_row = hstack((csr_matrix(-mean_returns[None, :]), csr_matrix((1, 1 + scenarios))))
    result = linprog(
        objective, A_ub=vstack((loss_rows, mean_row), format="csr"),
        b_ub=np.r_[np.zeros(scenarios), -minimum_return],
        A_eq=csr_matrix(np.r_[np.ones(assets), np.zeros(1 + scenarios)][None, :]),
        b_eq=[1.0], bounds=[(0.0, cap) for cap in caps] + [(None, None)] + [(0.0, None)] * scenarios,
        method="highs",
    )
    if not result.success:
        raise RuntimeError(f"CVaR solver failed: {result.message}")
    return result.x[:assets], comparison


def portfolio_tables(tickers, returns, proxies):
    caps = np.array([MAX_PROXY_WEIGHT if ticker in proxies else MAX_WEIGHT for ticker in tickers])
    weight_records, metric_records = [], []
    if caps.sum() < 1 - 1e-9:
        return pd.DataFrame(), pd.DataFrame()

    annual = np.expm1(returns[1:].sum(axis=1))
    periods = [("2027 full year", annual)]
    periods.extend((str(month), np.expm1(returns[1:, i, :])) for i, month in enumerate(REPORT_MONTHS))
    for period, scenarios in periods:
        optimal, baseline = solve_cvar(scenarios, caps, CVAR_LEVEL)
        for ticker, weight, cap in zip(tickers, optimal, caps):
            weight_records.append({"Ticker": ticker, "Period": period, "Weight": weight, "Cap": cap})
        for name, weights in (("Minimum CVaR", optimal), ("Capped equal weight", baseline)):
            mean, var, cvar = risk_stats(scenarios @ weights, CVAR_LEVEL)
            metric_records.append(
                {"Portfolio": name, "Period": period, "Mean return": mean, "VaR loss": var, "CVaR loss": cvar}
            )
    return pd.DataFrame(weight_records), pd.DataFrame(metric_records)


def correlation_table(monthly, daily, monthly_overlap, daily_overlap, models, proxies):
    rows = []
    for ticker in monthly.columns:
        monthly_peers = ranked_peers(monthly, ticker, monthly.columns)[:PEER_COUNT]
        daily_peers = ranked_peers(daily, ticker, daily.columns)[:PEER_COUNT]
        model, proxy = models.get(ticker), proxies.get(ticker)
        rows.append({
            "Ticker": ticker,
            "Monthly Pearson peers": ", ".join(
                f"{peer} {monthly.at[ticker, peer]:+.2f} ({monthly_overlap.at[ticker, peer]}m)"
                for peer in monthly_peers
            ),
            "Recent daily Pearson peers": ", ".join(
                f"{peer} {daily.at[ticker, peer]:+.2f} ({daily_overlap.at[ticker, peer]}d)"
                for peer in daily_peers
            ),
            "Forecast model inputs": ", ".join(model.peers if model else proxy.peers if proxy else []),
            "Proxy beta": proxy.beta if proxy else np.nan,
            "Proxy calibration days": proxy.calibration_days if proxy else np.nan,
        })
    return pd.DataFrame(rows)


def matrix_chart(matrices):
    figure = go.Figure()
    for index, (label, matrix) in enumerate(matrices):
        figure.add_trace(go.Heatmap(
            name=label, z=matrix.to_numpy(), x=matrix.columns.tolist(), y=matrix.index.tolist(),
            visible=index == 0, zmin=-1, zmax=1, zmid=0,
            colorscale=[[0, "#963c66"], [0.5, "#f5f7ff"], [1, "#075e71"]],
            hovertemplate="%{y} × %{x}<br>Pearson r %{z:.3f}<extra></extra>",
            hoverongaps=False,
        ))
    buttons = [
        dict(label=label, method="update", args=[{"visible": [i == j for j in range(len(matrices))]}])
        for i, (label, _) in enumerate(matrices)
    ]
    figure.update_layout(
        height=550, margin=dict(l=65, r=44, t=62, b=40),
        updatemenus=[dict(buttons=buttons, x=0, y=1.13, xanchor="left")],
    )
    figure.update_yaxes(autorange="reversed")
    return figure


def price_chart(monthly, tickers):
    figure = go.Figure()
    trace_names = (
        ("End price P05", "5th percentile", "#8095ac", "dot"),
        ("End price P95", "95th percentile", "#8095ac", "dot"),
        ("Forecast close", "Forecast", "#035f80", "solid"),
        ("Entry", "Entry", "#137447", "dash"),
        ("Exit target", "Exit target", "#a15812", "dash"),
        ("Stop", "Stop", "#a13e55", "dash"),
    )
    for i, ticker in enumerate(tickers):
        subset = monthly.loc[monthly["Ticker"] == ticker]
        for field, name, color, dash in trace_names:
            figure.add_trace(go.Scatter(
                x=subset["Month"], y=subset[field], name=name, mode="lines+markers",
                line=dict(color=color, dash=dash), visible=i == 0,
                hovertemplate="%{x}<br>$%{y:,.2f}<extra>%{fullData.name}</extra>",
            ))
    width = len(trace_names)
    buttons = [
        dict(label=ticker, method="update", args=[{"visible": [j // width == i for j in range(len(figure.data))]}])
        for i, ticker in enumerate(tickers)
    ]
    figure.update_layout(
        height=430, margin=dict(l=56, r=35, t=65, b=52), yaxis_title="Price (USD)",
        xaxis=dict(type="category", tickangle=-30),
        legend=dict(orientation="h", y=1.02, x=0.12),
        updatemenus=[dict(buttons=buttons, x=0, y=1.18, xanchor="left")],
    )
    return figure


def report_table(data, table_id):
    def cell(value, column):
        if pd.isna(value) or value == "":
            return "—"
        if column in {"Forecast return", "P(positive return)", "Weight", "Cap",
                      "Mean return", "VaR loss", "CVaR loss", "CV RMSE", "Zero-return RMSE"}:
            return f"{value:.1%}"
        if column in {"Start price", "Forecast close", "End price P05", "End price P50",
                      "End price P95", "Entry", "Exit target", "Stop"}:
            if 0 < value < 0.01:
                return f"${value:.4f}"
            return f"${value:,.2f}"
        if column in {"Reward / risk", "Proxy beta"}:
            return f"{value:.2f}"
        if column == "Proxy calibration days":
            return str(int(value))
        return escape(str(value))

    headings = "".join(f'<th scope="col">{escape(column)}</th>' for column in data.columns)
    rows = []
    for row in data.to_dict(orient="records"):
        attributes = "".join(
            f' data-{key.lower()}="{escape(str(row[key]), quote=True)}"'
            for key in ("Ticker", "Period") if key in row
        )
        cells = "".join(f"<td>{cell(value, column)}</td>" for column, value in row.items())
        rows.append(f"<tr{attributes}>{cells}</tr>")
    return (
        f'<div class="table-wrap"><table id="{table_id}"><thead><tr>{headings}</tr></thead>'
        f'<tbody>{"".join(rows)}</tbody></table></div>'
    )


def select_box(label, table_id, key, choices, include_all=True):
    options = ['<option value="">All</option>'] if include_all else []
    options.extend(f'<option value="{escape(value)}">{escape(value)}</option>' for value in choices)
    return (
        f'<label>{escape(label)} <select data-table="{table_id}" data-field="{key}">'
        f'{"".join(options)}</select></label>'
    )


def write_report(output, market, models, proxies, annual, monthly, matrices, peers,
                 weights, risk, paths, shared_rows, block_size, tickers):
    validation = pd.DataFrame([
        {"Ticker": ticker, "Training months": model.training_rows,
         "Validation months": len(model.residuals),
         "CV RMSE": model.rmse, "Zero-return RMSE": model.baseline_rmse}
        for ticker, model in models.items()
    ])
    requested_tickers = market.returns.columns
    missing = [ticker for ticker in requested_tickers if ticker not in tickers]
    notes = []
    if proxies:
        notes.append(
            f"Peer-XGBoost forecasts for {', '.join(proxies)} borrow forecasts from modeled tickers. "
            "These names have limited monthly history and a 5% portfolio weight cap."
        )
    if missing:
        notes.append(f"Forecast unavailable for {', '.join(missing)}. Check the symbols and the latest Yahoo close.")
    if market.last_full_month < market.as_of.to_period("M"):
        notes.append("The partial month uses the observed return through the cutoff plus a model forecast for its remaining NYSE sessions.")
    if block_size == 0:
        notes.append("Limited shared validation history required sampling observed residual rows and filling missing shocks from each ticker’s own residuals.")
    else:
        notes.append(f"The joint bootstrap uses {shared_rows} shared validation months and {block_size}-month residual blocks.")
    messages = "".join(f"<li>{escape(note)}</li>" for note in notes)
    monthly_filter = select_box("Ticker", "monthly-table", "ticker", requested_tickers)
    chart1 = price_chart(monthly, tickers).to_html(full_html=False, include_plotlyjs=True)
    chart2 = matrix_chart(matrices).to_html(full_html=False, include_plotlyjs=False)
    if weights.empty:
        portfolio_section = "<p>The available assets and weight caps do not support a fully invested portfolio.</p>"
    else:
        horizons = ["2027 full year", *map(str, REPORT_MONTHS)]
        portfolio_section = (
            '<div class="columns"><div>'
            + select_box("Risk period", "risk-table", "period", horizons, include_all=False)
            + report_table(risk, "risk-table") + "</div><div>"
            + select_box("Weight period", "weights-table", "period", horizons, include_all=False)
            + report_table(weights, "weights-table") + "</div></div>"
        )

    template = """<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>2027 portfolio forecast</title>
<style>
:root { color-scheme: light; font-family: system-ui, sans-serif; color: #17283a; background: #eef3f7; }
body { margin: 0; }
header, main { max-width: 1450px; margin: auto; padding: 22px clamp(12px, 3vw, 45px); }
h1 { margin: 0 0 8px; font-size: clamp(1.7rem, 4vw, 2.7rem); }
h2 { margin: 0 0 10px; font-size: 1.25rem; }
p, li { line-height: 1.55; }
.meta, p { color: #3f566b; }
nav { display: flex; flex-wrap: wrap; gap: 8px 18px; padding-top: 8px; }
nav a { color: #075e71; text-underline-offset: 3px; }
section { background: white; border: 1px solid #d8e3ed; border-radius: 12px; padding: 18px; margin-bottom: 15px; }
label { display: inline-flex; align-items: center; gap: 8px; margin: 5px 0 10px; }
select { font: inherit; padding: 5px 9px; color: inherit; border: 1px solid #a5b8c8; border-radius: 6px; }
.table-wrap { overflow: auto; max-height: 480px; border: 1px solid #dde6ee; border-radius: 8px; }
table { border-collapse: separate; border-spacing: 0; width: 100%; font-size: .87rem; }
th, td { padding: 9px 11px; border-bottom: 1px solid #e2ebf2; text-align: right; white-space: nowrap; }
th { position: sticky; top: 0; background: #e7f0f7; z-index: 1; }
th:first-child, td:first-child { text-align: left; }
tbody tr:nth-child(even) { background: #f7fafc; }
#peers-table td { white-space: normal; }
#peers-table td:nth-child(2), #peers-table td:nth-child(3) { min-width: 185px; }
.columns { display: grid; grid-template-columns: repeat(auto-fit, minmax(min(100%, 430px), 1fr)); gap: 18px; }
.columns > div { min-width: 0; }
</style></head>
<body>
<header>
  <h1>2027 portfolio forecast</h1>
  <p class="meta">@WATCHLIST@ · Yahoo prices through @QUOTE@ ·
  Monthly training through @MONTH@ · @PATHS@ simulated paths</p>
  <nav aria-label="Report sections">
    <a href="#annual">Full year</a><a href="#monthly">Monthly</a>
    <a href="#corr">Correlations</a><a href="#cvar">CVaR portfolio</a>
    <a href="#validation">Validation and method</a>
  </nav>
</header>
<main>
<section id="annual">
  <h2>Full-year 2027 forecasts</h2>
  <p>Returns compound January through December. Entry, exit and stop are model-implied levels in USD.</p>
  @ANNUAL@
</section>
<section id="monthly">
  <h2>Monthly forecasts and entry / exit levels</h2>
  @CHART1@
  @FILTER@
  @MONTHLY@
</section>
<section id="corr">
  <h2>Correlated tickers and model inputs</h2>
  <p>Peers are ranked by absolute historical Pearson correlation. The sign and
  shared sample size are shown for each pair. Monthly pairs need 12 common
  observations and recent daily pairs need eight observations in the last 90 sessions.
  The simulated full-year matrix uses annual scenario returns.</p>
  @PEERS@
  @CHART2@
</section>
<section id="cvar">
  <h2>Rockafellar–Uryasev CVaR portfolio</h2>
  <p>Each optimization uses a 95% loss threshold, long-only weights totaling
  100%, a 45% single-ticker cap and a 5% proxy cap. The scenario mean-return
  floor is the capped equal-weight portfolio’s scenario mean. The annual
  portfolio holds its initial weights in shares through December without
  rebalancing. Each monthly portfolio is a separate one-month optimization.
  VaR and CVaR are expressed as losses.</p>
  @PORTFOLIO@
</section>
<section id="validation">
  <h2>Validation and method</h2>
  @VALIDATION@
  <p>Each eligible ticker uses three chronological validation folds and
  an XGBoost model for one-month log returns. Monthly feature peers are
  selected using training data within each fold. RMSE is on the log-return
  scale. The comparison forecast is a monthly return of zero.</p>
  <p>Point forecasts roll forward through prior predictions. Scenario paths
  propagate centered validation errors jointly across assets. Monthly
  innovations are bounded before any partial-month adjustment. Peer forecasts
  apply a calibrated exposure to modeled peers and add resampled daily
  residual shocks. With insufficient paired data, they use unit exposure
  and pooled standardized shocks with a daily volatility floor.</p>
  <p>The latest raw close anchors prices. Returns are built from adjusted
  closes. Entry is the lower of the point start price and the 25th-percentile
  end price. The exit target is the higher of the point end price and
  median scenario end price. The stop uses simulated downside and volatility.
  Scenario bands are empirical model quantiles. Fees, taxes and execution
  prices are outside this research model.</p>
  <ul>@NOTES@</ul>
</section>
</main>
<script>
for (const selector of document.querySelectorAll("select[data-table]")) {
  const update = () => {
    const table = document.getElementById(selector.dataset.table);
    const field = selector.dataset.field;
    for (const row of table.tBodies[0].rows) {
      row.hidden = selector.value !== "" && row.dataset[field] !== selector.value;
    }
  };
  selector.addEventListener("change", update);
  update();
}
</script>
</body></html>
"""
    replacements = {
        "@WATCHLIST@": f"{len(requested_tickers)} requested "
                      f"{'ticker' if len(requested_tickers) == 1 else 'tickers'}",
        "@QUOTE@": market.quote_date.date().isoformat(), "@MONTH@": str(market.last_full_month),
        "@PATHS@": f"{paths:,}", "@ANNUAL@": report_table(annual, "annual-table"),
        "@CHART1@": chart1, "@FILTER@": monthly_filter,
        "@MONTHLY@": report_table(monthly, "monthly-table"), "@PEERS@": report_table(peers, "peers-table"),
        "@CHART2@": chart2, "@PORTFOLIO@": portfolio_section,
        "@VALIDATION@": report_table(validation, "validation-table"), "@NOTES@": messages,
    }
    for tag, content in replacements.items():
        template = template.replace(tag, content)
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(output.suffix + ".tmp")
    temporary.write_text(template, encoding="utf-8")
    temporary.replace(output)


def parse_tickers(value):
    """Accept comma-separated or whitespace-separated Yahoo Finance symbols."""
    symbols = re.split(r"[,\s]+", value.strip(" ,\t\r\n"))
    if not symbols or not symbols[0]:
        raise ValueError("Provide at least one ticker symbol.")
    for symbol in symbols:
        if not re.fullmatch(r"[A-Za-z0-9^][A-Za-z0-9.^=_-]*", symbol):
            raise ValueError(f"Invalid ticker symbol {symbol!r}.")
    return tuple(dict.fromkeys(symbol.upper() for symbol in symbols))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    watchlist = parser.add_mutually_exclusive_group(required=True)
    watchlist.add_argument("--tickers", nargs="+", help="Yahoo Finance symbols separated by spaces or commas")
    watchlist.add_argument("--tickers-file", type=Path, help="Plain-text file with symbols separated by spaces, commas, or newlines")
    parser.add_argument("--benchmark", help="Optional fallback benchmark symbol from the watchlist")
    parser.add_argument("--as-of", type=date.fromisoformat, help="Inclusive data cutoff, YYYY-MM-DD")
    parser.add_argument("--paths", type=int, default=1200, help="Bootstrap paths (default 1200)")
    parser.add_argument("--output", type=Path, default=Path("portfolio_2027.html"))
    args = parser.parse_args()
    try:
        value = (
            args.tickers_file.read_text(encoding="utf-8-sig")
            if args.tickers_file is not None
            else " ".join(args.tickers)
        )
        requested_tickers = parse_tickers(value)
    except (OSError, ValueError) as error:
        parser.error(str(error))

    benchmark = args.benchmark.strip().upper() if args.benchmark is not None else None
    if benchmark is not None and benchmark not in requested_tickers:
        parser.error("--benchmark must be one of the requested ticker symbols")

    latest = min(datetime.now(ZoneInfo("America/New_York")).date() - timedelta(days=1), CUTOFF)
    as_of = args.as_of or latest
    if not date(2026, 11, 1) <= as_of <= latest:
        parser.error(f"--as-of must be between 2026-11-01 and {latest.isoformat()}")
    if args.paths < 200:
        parser.error("--paths must be at least 200")

    market = download_data(pd.Timestamp(as_of), requested_tickers)
    models = fit_models(market)
    if not models:
        raise SystemExit("No ticker had enough usable monthly data for XGBoost validation.")
    proxies = fit_peer_models(market, models, benchmark)
    tickers, returns, starts, ends, shared_rows, block_size = simulate(market, models, proxies, args.paths)
    annual, monthly = forecast_tables(requested_tickers, tickers, returns, starts, ends, models)
    weights, risk = portfolio_tables(tickers, returns, proxies)
    monthly_corr, monthly_overlap = correlation_results(market.returns, MIN_TRAIN_MONTHS)
    daily_corr, daily_overlap = correlation_results(market.daily_returns.tail(DAILY_PEER_LOOKBACK), MIN_DAILY_PAIRS)
    annual_scenarios = pd.DataFrame(np.expm1(returns[1:].sum(axis=1)), columns=tickers)
    scenario_corr = annual_scenarios.corr().reindex(index=requested_tickers, columns=requested_tickers)
    matrices = [
        ("Historical monthly", monthly_corr),
        ("Recent daily", daily_corr),
        ("Simulated 2027 annual", scenario_corr),
    ]
    peers = correlation_table(monthly_corr, daily_corr, monthly_overlap, daily_overlap, models, proxies)
    output = args.output
    write_report(
        output, market, models, proxies, annual, monthly, matrices, peers, weights, risk,
        args.paths, shared_rows, block_size, tickers,
    )
    print(f"Created {output.resolve()}")


if __name__ == "__main__":
    main()
