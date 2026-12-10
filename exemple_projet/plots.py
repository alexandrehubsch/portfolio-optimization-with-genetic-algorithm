"""Matplotlib figures for the README (paper style, LaTeX rendering)."""

import shutil
from pathlib import Path

import matplotlib.animation as animation
import matplotlib.cm as cm
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import model

plt.style.use(Path(__file__).parent / "paper.mplstyle")
if not shutil.which("latex"):
    plt.rcParams["text.usetex"] = False

days_per_year = 365.0
# Colour roles are fixed across all figures (navy/steel-blue/slate palette).
color_model = "#1f3a5f"        # deep navy for SSVI curves
color_model_light = "#6f9cc8"  # light steel blue for SSVI finite-difference markers (same model, other method)
color_data = "#7aa6d2"         # light steel blue for Deribit market quotes
color_benchmark = "#8a919c"    # cool slate grey for the ATM lognormal reference
color_guide = "#b8b8b8"        # light grey for forward / ATM guide lines
color_zero = "#4a4a4a"         # dark grey for the zero reference line


def _maturity_cmap() -> mcolors.LinearSegmentedColormap:
    """Sequential steel-to-navy colormap matching the project palette."""
    return mcolors.LinearSegmentedColormap.from_list(
        "steel_navy", ["#a8c4e0", "#6f9cc8", "#3d6b99", "#1f3a5f", "#12243d"]
    )


def _maturity_norm(days: np.ndarray) -> mcolors.LogNorm:
    """Log scale on days so 7 to 112 day expiries are not squeezed into one shade."""
    return mcolors.LogNorm(vmin=float(days.min()), vmax=float(days.max()))


def _surface_cmap() -> mcolors.LinearSegmentedColormap:
    """Light-to-navy colormap matching the project palette."""
    return mcolors.LinearSegmentedColormap.from_list(
        "surface_navy", ["#e8eff7", "#a8c4e0", "#6f9cc8", "#1f3a5f"]
    )


def plot_ssvi_smiles(table: pd.DataFrame,
                     maturities: np.ndarray,
                     theta_curve: np.ndarray,
                     rho: float,
                     eta: float,
                     gamma: float,
                     snapshot_date: str,
                     output_path: Path) -> None:
    """Market implied volatility (points) and SSVI fit (line) against log-moneyness, one panel per maturity."""
    n_panels = min(6, len(maturities))
    selected = np.unique(np.linspace(0, len(maturities) - 1, n_panels).round().astype(int))

    fig, axes = plt.subplots(2, 3, figsize=(7.2, 4.4), sharey=True)
    flat_axes = axes.ravel()

    for ax_index, ax in enumerate(flat_axes):
        if ax_index >= len(selected):
            ax.set_visible(False)
            continue
        mat_idx = selected[ax_index]
        maturity = float(maturities[mat_idx])
        theta = float(theta_curve[mat_idx])
        slice_df = table.loc[table["time_to_maturity"] == maturity]
        k_slice = slice_df["log_moneyness"].to_numpy()
        vol_slice = slice_df["implied_volatility"].to_numpy() * 100.0

        k_line = np.linspace(k_slice.min(), k_slice.max(), 200)
        model_vol = model.ssvi_implied_volatility(k_line, maturity, theta, rho, eta, gamma) * 100.0

        ax.scatter(
            k_slice,
            vol_slice,
            s=13,
            color=color_data,
            alpha=0.9,
            edgecolors="white",
            linewidths=0.35,
            label="Deribit mark IV",
            zorder=3,
        )
        ax.plot(k_line, model_vol, color=color_model, linewidth=1.6, label="SSVI fit", zorder=2)
        ax.set_title(f"$T = {maturity * days_per_year:.0f}$ days")
        if ax_index >= 3:
            ax.set_xlabel(r"Log-moneyness $k = \ln(K / F_T)$")
        if ax_index % 3 == 0:
            ax.set_ylabel(r"Implied volatility (\%)")
        if ax_index == 0:
            ax.legend(
                loc="upper right",
                fontsize=7.2,
                borderpad=0.35,
                labelspacing=0.25,
                handlelength=1.4,
                handletextpad=0.45,
            )

    fig.suptitle(f"BTC implied volatility smiles, Deribit, {snapshot_date} UTC")
    fig.tight_layout()
    fig.savefig(output_path)
    plt.close(fig)


def plot_arbitrage_checks(log_moneyness_grid: np.ndarray,
                          maturities: np.ndarray,
                          total_variance_matrix: np.ndarray,
                          durrleman_matrix: np.ndarray,
                          output_path: Path) -> None:
    """Left: SSVI total variance w(k, T) per maturity (no crossing). Right: Durrleman g(k) per maturity (g >= 0)."""
    days = maturities * days_per_year
    cmap = _maturity_cmap()
    norm_days = _maturity_norm(days)

    fig, (ax_left, ax_right) = plt.subplots(1, 2, figsize=(7.6, 3.3))
    for i, day in enumerate(days):
        color = cmap(norm_days(day))
        ax_left.plot(log_moneyness_grid, total_variance_matrix[i], color=color, linewidth=1.3)
        ax_right.plot(log_moneyness_grid, durrleman_matrix[i], color=color, linewidth=1.3)

    ax_left.set_title("Calendar arbitrage check")
    ax_left.set_xlabel(r"Log-moneyness $k = \ln(K / F_T)$")
    ax_left.set_ylabel(r"Total implied variance $w(k, T)$")

    ax_right.axhline(0.0, color=color_zero, linewidth=0.9, linestyle="--")
    ax_right.set_title("Butterfly arbitrage check")
    ax_right.set_xlabel(r"Log-moneyness $k = \ln(K / F_T)$")
    ax_right.set_ylabel(r"Durrleman function $g(k)$")

    scalar_mappable = cm.ScalarMappable(norm=norm_days, cmap=cmap)
    fig.tight_layout()
    colorbar = fig.colorbar(scalar_mappable, ax=[ax_left, ax_right], pad=0.02, shrink=0.92)
    colorbar.set_ticks([10, 20, 50, 100, 200], labels=["10", "20", "50", "100", "200"])
    colorbar.minorticks_off()
    colorbar.outline.set_linewidth(0.6)
    colorbar.set_label("Time to expiry (days, log scale)")
    fig.savefig(output_path)
    plt.close(fig)


def plot_risk_neutral_density(strike_grid: np.ndarray,
                              ssvi_density: np.ndarray,
                              strikes_inner: np.ndarray,
                              breeden_litzenberger_density: np.ndarray,
                              lognormal_density: np.ndarray,
                              raw_strikes: np.ndarray,
                              raw_density: np.ndarray,
                              forward: float,
                              days_to_expiry: float,
                              output_path: Path) -> None:
    """Left: raw Breeden-Litzenberger on market mid quotes vs SSVI. Right: SSVI vs ATM lognormal."""
    fig, (ax_raw, ax_ssvi) = plt.subplots(1, 2, figsize=(7.6, 3.4))
    x_min, x_max = 0.4 * forward, 1.8 * forward
    y_max = 1.12 * max(float(np.max(ssvi_density)), float(np.max(raw_density)))
    y_min = min(float(np.min(raw_density)), 0.0) - 0.04 * y_max
    legend_style = dict(
        loc="upper right",
        fontsize=7.2,
        borderpad=0.35,
        labelspacing=0.25,
        handlelength=1.4,
        handletextpad=0.45,
    )

    ax_raw.plot(strike_grid, ssvi_density, color=color_model, linewidth=1.7, label="SSVI (Durrleman)")
    ax_raw.plot(
        raw_strikes,
        raw_density,
        "o-",
        color=color_data,
        markersize=2.5,
        linewidth=0.9,
        alpha=0.9,
        label="Raw Deribit mid",
    )
    ax_raw.axhline(0.0, color=color_zero, linewidth=0.8)
    ax_raw.axvline(forward, color=color_guide, linewidth=1.0, linestyle=":")
    ax_raw.set_xlim(x_min, x_max)
    ax_raw.set_ylim(y_min, y_max)
    ax_raw.set_title("Direct differentiation (raw quotes)", pad=12)
    ax_raw.set_xlabel("BTC price at expiry (USD)")
    ax_raw.set_ylabel("Risk-neutral density")
    ax_raw.legend(**legend_style)

    stride = max(1, len(strikes_inner) // 80)
    ax_ssvi.plot(strike_grid, ssvi_density, color=color_model, linewidth=1.7, label="SSVI (Durrleman)")
    ax_ssvi.plot(
        strikes_inner[::stride],
        breeden_litzenberger_density[::stride],
        "o",
        color=color_model_light,
        markerfacecolor="white",
        markeredgewidth=0.9,
        markersize=3.0,
        label="SSVI (FD)",
    )
    ax_ssvi.plot(
        strike_grid,
        lognormal_density,
        color=color_benchmark,
        linestyle="--",
        linewidth=1.5,
        label="Lognormal (ATM)",
    )
    ax_ssvi.axhline(0.0, color=color_zero, linewidth=0.8)
    ax_ssvi.axvline(forward, color=color_guide, linewidth=1.0, linestyle=":", label=r"Forward $F_T$")
    ax_ssvi.set_xlim(x_min, x_max)
    ax_ssvi.set_ylim(y_min, y_max)
    ax_ssvi.set_title("Smoothed SSVI vs lognormal", pad=12)
    ax_ssvi.set_xlabel("BTC price at expiry (USD)")
    ax_ssvi.legend(**legend_style)

    fig.suptitle(f"Risk-neutral density of BTC at $T = {days_to_expiry:.0f}$ days")
    fig.tight_layout()
    fig.savefig(output_path)
    plt.close(fig)


def plot_ssvi_surface_3d(table: pd.DataFrame,
                         maturities: np.ndarray,
                         theta_curve: np.ndarray,
                         rho: float,
                         eta: float,
                         gamma: float,
                         snapshot_date: str,
                         output_path: Path) -> None:
    """Slowly rotating 3D GIF of the calibrated SSVI volatility surface overlaid with Deribit quotes."""
    k_min, k_max = -0.6, 0.9
    k_grid = np.linspace(k_min, k_max, 65)
    t_grid = np.linspace(float(maturities.min()), float(maturities.max()), 55)
    theta_grid = np.interp(t_grid, maturities, theta_curve)

    k_mesh, t_mesh = np.meshgrid(k_grid, t_grid)
    theta_mesh = theta_grid[:, None]
    vol_mesh = model.ssvi_implied_volatility(k_mesh, t_mesh, theta_mesh, rho, eta, gamma) * 100.0

    visible = table.loc[(table["log_moneyness"] >= k_min) & (table["log_moneyness"] <= k_max)]
    cmap = _surface_cmap()

    fig = plt.figure(figsize=(6.6, 4.5))
    ax = fig.add_subplot(111, projection="3d")
    ax.plot_surface(
        k_mesh,
        t_mesh * days_per_year,
        vol_mesh,
        cmap=cmap,
        alpha=0.85,
        edgecolor="none",
        antialiased=True,
    )
    ax.scatter(
        visible["log_moneyness"].to_numpy(),
        visible["time_to_maturity"].to_numpy() * days_per_year,
        visible["implied_volatility"].to_numpy() * 100.0,
        color=color_data,
        s=11,
        alpha=0.95,
        edgecolors="none",
        depthshade=False,
        label="Deribit mark IV",
    )

    for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
        axis.pane.fill = False
        axis.pane.set_edgecolor("0.88")
    ax.set_box_aspect((1.15, 1.15, 0.85), zoom=0.86)
    ax.set_xticks([-0.6, -0.3, 0.0, 0.3, 0.6, 0.9])
    ax.set_xlabel(r"Log-moneyness $k$", labelpad=8)
    ax.set_ylabel("Time to expiry (days)", labelpad=9)
    ax.set_zlabel(r"Implied volatility (\%)", labelpad=8)
    fig.suptitle(f"Calibrated SSVI volatility surface, Deribit, {snapshot_date} UTC", y=0.96)
    ax.legend(loc="upper right", fontsize=7.5, borderpad=0.35, handletextpad=0.4)
    fig.subplots_adjust(left=0.14, right=0.96, bottom=0.06, top=0.90)

    n_frames = 72
    phases = np.linspace(0.0, 2.0 * np.pi, n_frames, endpoint=False)
    azimuths = -135.0 + 20.0 * np.sin(phases)  # gentle 40-degree sweep inside one quadrant (no axis jump)

    def update(frame: int) -> None:
        ax.view_init(elev=28.0, azim=float(azimuths[frame]))

    anim = animation.FuncAnimation(fig, update, frames=n_frames, interval=100)
    anim.save(output_path, writer=animation.PillowWriter(fps=10), dpi=150)
    plt.close(fig)


def plot_term_structure_densities(maturities: np.ndarray,
                                  theta_curve: np.ndarray,
                                  rho: float,
                                  eta: float,
                                  gamma: float,
                                  downside_prob_ssvi: np.ndarray,
                                  downside_prob_lognormal: np.ndarray,
                                  output_path: Path) -> None:
    """Left: log-return risk-neutral densities p_T(k) across maturities. Right: Q(S_T < 0.8 F_T) term structure."""
    days = maturities * days_per_year
    cmap = _maturity_cmap()

    fig, (ax_pdf, ax_tail) = plt.subplots(1, 2, figsize=(7.6, 3.3))

    k_grid = np.linspace(-1.2, 1.0, 601)
    selected = np.unique(np.linspace(0, len(maturities) - 1, min(5, len(maturities))).round().astype(int))
    # discrete legend: space colours evenly by rank so every curve gets its own shade
    curve_colors = cmap(np.linspace(0.0, 1.0, len(selected)))
    for idx, curve_color in zip(selected, curve_colors):
        day = float(days[idx])
        density_k = model.density_from_durrleman(k_grid, float(theta_curve[idx]), rho, eta, gamma)
        ax_pdf.plot(
            k_grid,
            density_k,
            color=curve_color,
            linewidth=1.4,
            label=f"$T = {day:.0f}$ d",
        )
    ax_pdf.axvline(0.0, color=color_guide, linewidth=0.9, linestyle=":")
    ax_pdf.set_xlim(-1.2, 1.0)
    ax_pdf.set_title("Log-return density across expiries")
    ax_pdf.set_xlabel(r"Log-return $k = \ln(S_T / F_T)$")
    ax_pdf.set_ylabel(r"Risk-neutral density $p_T(k)$")
    ax_pdf.legend(
        loc="upper left",
        fontsize=7.2,
        borderpad=0.35,
        labelspacing=0.25,
        handlelength=1.4,
        handletextpad=0.45,
    )

    ax_tail.plot(
        days,
        downside_prob_ssvi * 100.0,
        "o-",
        color=color_model,
        linewidth=1.5,
        markersize=4.0,
        label="SSVI",
    )
    ax_tail.plot(
        days,
        downside_prob_lognormal * 100.0,
        "s--",
        color=color_benchmark,
        linewidth=1.4,
        markersize=3.6,
        label="Lognormal (ATM)",
    )
    ax_tail.fill_between(
        days,
        downside_prob_lognormal * 100.0,
        downside_prob_ssvi * 100.0,
        color=color_model_light,
        alpha=0.22,
        linewidth=0.0,
        label="Skew tail gap",
    )
    ax_tail.set_title(r"Downside tail $Q(S_T < 0.8\,F_T)$")
    ax_tail.set_xlabel("Time to expiry (days)")
    ax_tail.set_ylabel(r"Risk-neutral probability (\%)")
    ax_tail.legend(
        loc="lower right",
        fontsize=7.2,
        borderpad=0.35,
        labelspacing=0.25,
        handlelength=1.4,
        handletextpad=0.45,
    )

    fig.tight_layout()
    fig.savefig(output_path)
    plt.close(fig)
