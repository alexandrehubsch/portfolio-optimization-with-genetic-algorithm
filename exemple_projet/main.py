"""Load a Deribit BTC option snapshot, calibrate SSVI, check static arbitrage, extract densities, save figures."""

import json
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

import model
import plots

data_dir = Path("data")
figures_dir = Path("figures")
currency = "BTC"
deribit_url = (
    "https://www.deribit.com/api/v2/public/get_book_summary_by_currency"
    f"?currency={currency}&kind=option"
)
min_days_to_expiry = 7
max_abs_log_moneyness = 1.0
min_strikes_per_expiry = 5
density_target_days = 30
days_per_year = 365.0
required_columns = [
    "instrument_name",
    "mark_iv",
    "underlying_price",
    "bid_price",
    "ask_price",
    "open_interest",
    "creation_timestamp",
]


def download_deribit_snapshot() -> pd.DataFrame:
    """Download the summary of every listed option from the public Deribit API (no key needed)."""
    request = urllib.request.Request(deribit_url, headers={"User-Agent": "python-urllib"})
    with urllib.request.urlopen(request, timeout=30) as response:
        payload = json.load(response)
    if "result" not in payload or not payload["result"]:
        raise RuntimeError("Deribit API returned an empty or missing 'result' field.")
    table = pd.DataFrame(payload["result"])
    return table[required_columns].copy()


def load_or_download_snapshot() -> pd.DataFrame:
    """Read the most recent CSV snapshot in data/, or download one and save it there."""
    snapshot_files = sorted(data_dir.glob("btc_options_*.csv"))
    if snapshot_files:
        return pd.read_csv(snapshot_files[-1])
    table = download_deribit_snapshot()
    snapshot_date = pd.to_datetime(table["creation_timestamp"].max(), unit="ms", utc=True)
    filename = f"btc_options_{snapshot_date:%Y%m%d_%H%M}.csv"
    data_dir.mkdir(exist_ok=True)
    table.to_csv(data_dir / filename, index=False)
    return table


def parse_instrument_names(table: pd.DataFrame) -> pd.DataFrame:
    """Split 'BTC-26MAR27-40000-C' into expiry (08:00 UTC), strike and option type columns."""
    table = table.copy()
    parts = table["instrument_name"].str.split("-", expand=True)
    table["expiry"] = pd.to_datetime(parts[1], format="%d%b%y", utc=True) + pd.Timedelta(hours=8)
    table["strike"] = parts[2].astype(float)
    table["option_type"] = parts[3]
    return table


def clean_option_chain(table: pd.DataFrame) -> pd.DataFrame:
    """Keep liquid out-of-the-money options and add time_to_maturity, log_moneyness, total_variance."""
    table = table.copy()
    snapshot_time = pd.to_datetime(table["creation_timestamp"].max(), unit="ms", utc=True)
    table["time_to_maturity"] = (table["expiry"] - snapshot_time).dt.total_seconds() / (
        days_per_year * 24.0 * 3600.0
    )
    table["forward"] = table["underlying_price"]
    table["log_moneyness"] = np.log(table["strike"] / table["forward"])
    table["implied_volatility"] = table["mark_iv"] / 100.0
    table["total_variance"] = table["implied_volatility"] ** 2 * table["time_to_maturity"]

    is_otm = ((table["option_type"] == "C") & (table["strike"] >= table["forward"])) | (
        (table["option_type"] == "P") & (table["strike"] < table["forward"])
    )
    valid = (
        is_otm
        & (table["bid_price"] > 0.0)
        & (table["implied_volatility"] > 0.0)
        & (table["time_to_maturity"] >= min_days_to_expiry / days_per_year)
        & (table["log_moneyness"].abs() <= max_abs_log_moneyness)
    )
    table = table.loc[valid].copy()
    strikes_per_expiry = table.groupby("expiry")["strike"].transform("size")
    table = table.loc[strikes_per_expiry >= min_strikes_per_expiry].copy()
    if table.empty:
        raise RuntimeError("No options left after cleaning filters.")
    return table.sort_values(["time_to_maturity", "log_moneyness"]).reset_index(drop=True)


def main():
    raw_snapshot = load_or_download_snapshot()
    snapshot_timestamp = pd.to_datetime(raw_snapshot["creation_timestamp"].max(), unit="ms", utc=True)
    snapshot_date_str = snapshot_timestamp.strftime("%Y-%m-%d %H:%M")

    table = clean_option_chain(parse_instrument_names(raw_snapshot))
    time_to_maturity = table["time_to_maturity"].to_numpy()
    log_moneyness = table["log_moneyness"].to_numpy()
    implied_volatility = table["implied_volatility"].to_numpy()
    total_variance = table["total_variance"].to_numpy()

    maturities, theta_curve = model.atm_total_variance_curve(
        time_to_maturity, log_moneyness, total_variance
    )
    theta_per_option = theta_curve[np.searchsorted(maturities, time_to_maturity)]

    print(f"snapshot: {snapshot_date_str}, {len(table)} options, {len(maturities)} expiries")

    rho, eta, gamma = model.calibrate_ssvi(
        log_moneyness, time_to_maturity, implied_volatility, theta_per_option
    )
    constraint_value = eta * (1.0 + abs(rho))
    print(f"ssvi params: rho={rho:.4f}, eta={eta:.4f}, gamma={gamma:.4f} (bound={constraint_value:.4f})")

    fitted_vol = model.ssvi_implied_volatility(
        log_moneyness, time_to_maturity, theta_per_option, rho, eta, gamma
    )
    table["squared_error"] = (fitted_vol - implied_volatility) ** 2
    overall_rmse = np.sqrt(table["squared_error"].mean()) * 100.0
    rmse_by_expiry = np.sqrt(table.groupby("expiry")["squared_error"].mean()) * 100.0
    print(f"rmse: {overall_rmse:.2f} vol pts (shortest={rmse_by_expiry.iloc[0]:.2f})")

    k_grid = np.linspace(-1.5, 1.5, 601)
    min_g_per_expiry = model.check_butterfly_arbitrage(k_grid, theta_curve, rho, eta, gamma)
    min_calendar_gap = model.check_calendar_arbitrage(k_grid, theta_curve, rho, eta, gamma)
    print(f"arb check: min_g={np.min(min_g_per_expiry):.6f}, min_cal={min_calendar_gap:.6f}")
    if np.min(min_g_per_expiry) < 0.0 or min_calendar_gap < 0.0:
        raise RuntimeError("Static arbitrage detected after constrained calibration.")

    target_index = int(np.argmin(np.abs(maturities * days_per_year - density_target_days)))
    t_star = float(maturities[target_index])
    theta_star = float(theta_curve[target_index])
    slice_star = table.loc[table["time_to_maturity"] == t_star].copy()
    forward_star = float(slice_star["forward"].iloc[0])
    days_star = t_star * days_per_year

    raw_slice = slice_star.loc[slice_star["ask_price"] > 0.0].sort_values("strike")
    raw_strikes = raw_slice["strike"].to_numpy()
    mid_usd = 0.5 * (raw_slice["bid_price"].to_numpy() + raw_slice["ask_price"].to_numpy()) * forward_star
    # Convert OTM puts to calls via undiscounted put-call parity
    raw_call_prices = np.where(
        raw_slice["option_type"].to_numpy() == "P",
        mid_usd + forward_star - raw_strikes,
        mid_usd,
    )
    raw_strikes_inner, q_raw = model.breeden_litzenberger_nonuniform(raw_strikes, raw_call_prices)
    print(
        f"raw BL (T={days_star:.1f}d): neg={int(np.sum(q_raw < 0.0))}/{len(q_raw)}, "
        f"int={np.trapezoid(q_raw, raw_strikes_inner):.4f}"
    )

    half_span = 6.0 * np.sqrt(theta_star)
    strike_grid = np.linspace(
        forward_star * np.exp(-half_span),
        forward_star * np.exp(half_span),
        4001,
    )
    k_density = np.log(strike_grid / forward_star)
    q_ssvi = model.density_from_durrleman(k_density, theta_star, rho, eta, gamma) / strike_grid

    w_density = model.ssvi_total_variance(k_density, theta_star, rho, eta, gamma)
    call_prices = model.black_call_price(forward_star, strike_grid, w_density)
    strikes_inner, q_bl = model.breeden_litzenberger_density(strike_grid, call_prices)
    q_lognormal = model.lognormal_density(strike_grid, forward_star, theta_star)

    mass = float(np.trapezoid(q_ssvi, strike_grid))
    mean_price = float(np.trapezoid(strike_grid * q_ssvi, strike_grid))
    max_method_diff = float(np.max(np.abs(q_bl - q_ssvi[1:-1])))
    prob_down_ssvi = model.probability_below(strike_grid, q_ssvi, 0.8 * forward_star)
    prob_down_ln = model.probability_below(strike_grid, q_lognormal, 0.8 * forward_star)

    print(
        f"ssvi density (T={days_star:.1f}d): int={mass:.5f}, E[S_T]={mean_price:.1f}, "
        f"max|fd-durr|={max_method_diff:.2e}, P(S_T<0.8F)={100.0 * prob_down_ssvi:.2f}% "
        f"(lognormal={100.0 * prob_down_ln:.2f}%)"
    )

    total_variance_matrix = np.vstack(
        [model.ssvi_total_variance(k_grid, theta, rho, eta, gamma) for theta in theta_curve]
    )
    durrleman_rows = []
    for theta in theta_curve:
        w_slice, dw_slice, d2w_slice = model.ssvi_total_variance_derivatives(
            k_grid, theta, rho, eta, gamma
        )
        durrleman_rows.append(model.durrleman_g(k_grid, w_slice, dw_slice, d2w_slice))
    durrleman_matrix = np.vstack(durrleman_rows)

    downside_prob_ssvi = np.empty(len(maturities))
    downside_prob_lognormal = np.empty(len(maturities))
    for i, theta in enumerate(theta_curve):
        span = 6.0 * np.sqrt(theta)
        norm_strikes = np.linspace(np.exp(-span), np.exp(span), 4001)
        norm_k = np.log(norm_strikes)
        q_ssvi_i = model.density_from_durrleman(norm_k, float(theta), rho, eta, gamma) / norm_strikes
        q_ln_i = model.lognormal_density(norm_strikes, 1.0, float(theta))
        downside_prob_ssvi[i] = model.probability_below(norm_strikes, q_ssvi_i, 0.8)
        downside_prob_lognormal[i] = model.probability_below(norm_strikes, q_ln_i, 0.8)

    figures_dir.mkdir(exist_ok=True)
    plots.plot_ssvi_smiles(
        table, maturities, theta_curve, rho, eta, gamma, snapshot_date_str, figures_dir / "01_ssvi_smiles.png"
    )
    plots.plot_ssvi_surface_3d(
        table, maturities, theta_curve, rho, eta, gamma, snapshot_date_str, figures_dir / "02_ssvi_surface_3d.gif"
    )
    plots.plot_arbitrage_checks(
        k_grid, maturities, total_variance_matrix, durrleman_matrix, figures_dir / "03_arbitrage_checks.png"
    )
    plots.plot_risk_neutral_density(
        strike_grid,
        q_ssvi,
        strikes_inner,
        q_bl,
        q_lognormal,
        raw_strikes_inner,
        q_raw,
        forward_star,
        days_star,
        figures_dir / "04_risk_neutral_density.png",
    )
    plots.plot_term_structure_densities(
        maturities,
        theta_curve,
        rho,
        eta,
        gamma,
        downside_prob_ssvi,
        downside_prob_lognormal,
        figures_dir / "05_term_structure_densities.png",
    )
    print(f"saved figures to {figures_dir}")


if __name__ == "__main__":
    main()
