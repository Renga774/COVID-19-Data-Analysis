"""
Visualization Module for COVID-19 Data Analysis.

Generates six publication-ready PNG charts saved to the ``outputs/`` directory:
1. ``cases_trend.png``        - Daily global confirmed cases and 7-day rolling average.
2. ``top_10_countries.png``   - Top 10 countries by cumulative confirmed cases.
3. ``death_analysis.png``     - Top 10 countries by total deaths & Case Fatality Rate comparison.
4. ``monthly_trend.png``      - Monthly new confirmed cases and deaths across pandemic waves.
5. ``cases_vs_deaths.png``    - Country-level confirmed cases vs. deaths scatter (log-log scale).
6. ``country_comparison.png`` - Cumulative confirmed-case trajectories for top 6 countries.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd
import seaborn as sns

try:
    from src.analysis import run_full_eda
    from src.data_cleaning import clean_covid_data, get_project_root
except ImportError:
    from analysis import run_full_eda
    from data_cleaning import clean_covid_data, get_project_root


def configure_plot_style() -> None:
    """Apply consistent Seaborn/Matplotlib styling across all charts."""
    sns.set_theme(style="whitegrid", context="notebook")
    plt.rcParams.update(
        {
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "axes.edgecolor": "#CCCCCC",
            "axes.linewidth": 0.8,
            "grid.color": "#EAEAEA",
            "grid.linestyle": "--",
            "grid.linewidth": 0.7,
            "font.family": "sans-serif",
            "axes.titleweight": "bold",
        }
    )


def _format_count(value: float, _pos: int | None = None) -> str:
    """Format large numbers cleanly into M (millions) or K (thousands)."""
    abs_val = abs(value)
    if abs_val >= 1_000_000:
        formatted = f"{value / 1_000_000:.1f}M"
        return formatted.replace(".0M", "M")
    if abs_val >= 1_000:
        formatted = f"{value / 1_000:.0f}K"
        return formatted
    return f"{int(value)}"


def _clean_spines(ax: plt.Axes) -> None:
    """Remove top and right spines for a cleaner visual layout."""
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def _save_and_close(fig: plt.Figure, output_path: Path, show: bool = False) -> Path:
    """Save figure at 300 DPI and close it unless interactive display is requested."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=300, bbox_inches="tight", facecolor="white")
    if show:
        plt.show()
    plt.close(fig)
    return output_path


def plot_daily_cases_trend(
    daily_df: pd.DataFrame,
    peaks: dict[str, Any],
    output_dir: Path,
    show: bool = False,
) -> Path:
    """1. Daily global COVID-19 confirmed cases line chart with 7-day rolling average."""
    fig, ax = plt.subplots(figsize=(13, 6))

    ax.fill_between(
        daily_df["Date"],
        daily_df["Daily_Confirmed"],
        color="#90CAF9",
        alpha=0.45,
        label="Daily New Cases",
    )
    ax.plot(
        daily_df["Date"],
        daily_df["Daily_Confirmed"],
        color="#42A5F5",
        linewidth=0.7,
        alpha=0.7,
    )
    ax.plot(
        daily_df["Date"],
        daily_df["Cases_7d_Avg"],
        color="#B71C1C",
        linewidth=2.3,
        label="7-Day Rolling Average",
    )

    peak_7d_date = pd.to_datetime(peaks["peak_7d_cases_date"])
    peak_7d_val = peaks["peak_7d_cases_value"]
    ax.scatter([peak_7d_date], [peak_7d_val], color="#B71C1C", s=55, zorder=5)
    ax.annotate(
        f"Omicron Peak (7-Day Avg)\n{peak_7d_val / 1e6:.2f}M cases/day\n({peaks['peak_7d_cases_date']})",
        xy=(peak_7d_date, peak_7d_val),
        xytext=(peak_7d_date - pd.Timedelta(days=190), peak_7d_val * 0.92),
        fontsize=9.5,
        fontweight="semibold",
        color="#7F0000",
        bbox={"boxstyle": "round,pad=0.35", "fc": "#FFF8E1", "ec": "#D32F2F", "alpha": 0.95},
        arrowprops={"arrowstyle": "->", "color": "#B71C1C", "lw": 1.3},
    )

    ax.set_title(
        "Global Daily COVID-19 Confirmed Cases Trend (Jan 2020 - Apr 2022)",
        fontsize=14,
        pad=14,
    )
    ax.set_xlabel("Date", fontsize=11, labelpad=8)
    ax.set_ylabel("Daily New Confirmed Cases", fontsize=11, labelpad=8)
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(_format_count))
    ax.xaxis.set_major_locator(mdates.MonthLocator(interval=3))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
    plt.setp(ax.get_xticklabels(), rotation=30, ha="right")
    ax.set_ylim(bottom=0)
    ax.legend(loc="upper left", frameon=True, facecolor="white", framealpha=0.9)
    _clean_spines(ax)
    fig.tight_layout()

    return _save_and_close(fig, output_dir / "cases_trend.png", show=show)


def plot_top_10_countries(
    top_10_cases: pd.DataFrame,
    output_dir: Path,
    show: bool = False,
) -> Path:
    """2. Top 10 countries by cumulative confirmed cases horizontal bar chart."""
    plot_df = top_10_cases.sort_values("Confirmed", ascending=True).copy()

    fig, ax = plt.subplots(figsize=(12, 6.5))
    colors = sns.color_palette("Blues", n_colors=len(plot_df) + 2)[2:]
    bars = ax.barh(plot_df["Country"], plot_df["Confirmed"], color=colors, edgecolor="#1A237E", linewidth=0.5)

    max_val = plot_df["Confirmed"].max()
    for bar, (_, row) in zip(bars, plot_df.iterrows()):
        width = bar.get_width()
        label = f"{width / 1_000_000:.2f}M ({row['Share_Global_Cases_Pct']:.1f}%)"
        ax.text(
            width + max_val * 0.012,
            bar.get_y() + bar.get_height() / 2,
            label,
            va="center",
            ha="left",
            fontsize=9.5,
            color="#1F2937",
            fontweight="medium",
        )

    ax.set_title(
        "Top 10 Countries by Cumulative COVID-19 Confirmed Cases (as of Apr 16, 2022)",
        fontsize=13.5,
        pad=14,
    )
    ax.set_xlabel("Cumulative Confirmed Cases", fontsize=11, labelpad=8)
    ax.set_ylabel("Country", fontsize=11, labelpad=8)
    ax.xaxis.set_major_formatter(mticker.FuncFormatter(_format_count))
    ax.set_xlim(0, max_val * 1.24)
    ax.grid(axis="y", visible=False)
    _clean_spines(ax)
    fig.tight_layout()

    return _save_and_close(fig, output_dir / "top_10_countries.png", show=show)


def plot_death_analysis(
    top_10_deaths: pd.DataFrame,
    top_10_cfr_major: pd.DataFrame,
    global_cfr_pct: float,
    output_dir: Path,
    show: bool = False,
) -> Path:
    """3. Deaths comparison chart: absolute death toll vs. Case Fatality Rate."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6.5))

    # Left panel: Top 10 by Total Deaths
    deaths_df = top_10_deaths.sort_values("Deaths", ascending=True)
    red_palette = sns.color_palette("Reds", n_colors=len(deaths_df) + 2)[2:]
    bars1 = ax1.barh(
        deaths_df["Country"],
        deaths_df["Deaths"],
        color=red_palette,
        edgecolor="#7F1D1D",
        linewidth=0.5,
    )
    max_d = deaths_df["Deaths"].max()
    for bar, (_, row) in zip(bars1, deaths_df.iterrows()):
        w = bar.get_width()
        ax1.text(
            w + max_d * 0.015,
            bar.get_y() + bar.get_height() / 2,
            f"{int(w):,} ({row['Death_Rate_Pct']:.2f}% CFR)",
            va="center",
            ha="left",
            fontsize=8.8,
            color="#1F2937",
        )

    ax1.set_title("Top 10 Countries by Total Reported Deaths", fontsize=12.5, pad=10)
    ax1.set_xlabel("Cumulative Deaths", fontsize=10.5)
    ax1.set_ylabel("Country", fontsize=10.5)
    ax1.xaxis.set_major_formatter(mticker.FuncFormatter(_format_count))
    ax1.set_xlim(0, max_d * 1.38)
    ax1.grid(axis="y", visible=False)
    _clean_spines(ax1)

    # Right panel: Top 10 Case Fatality Rate (countries with >= 100k confirmed cases)
    cfr_df = top_10_cfr_major.sort_values("Death_Rate_Pct", ascending=True)
    orange_palette = sns.color_palette("Oranges", n_colors=len(cfr_df) + 2)[2:]
    bars2 = ax2.barh(
        cfr_df["Country"],
        cfr_df["Death_Rate_Pct"],
        color=orange_palette,
        edgecolor="#9A3412",
        linewidth=0.5,
    )
    max_cfr = cfr_df["Death_Rate_Pct"].max()
    for bar in bars2:
        w = bar.get_width()
        ax2.text(
            w + max_cfr * 0.015,
            bar.get_y() + bar.get_height() / 2,
            f"{w:.2f}%",
            va="center",
            ha="left",
            fontsize=9,
            color="#1F2937",
        )

    ax2.axvline(
        global_cfr_pct,
        color="#1D4ED8",
        linestyle="--",
        linewidth=1.6,
        label=f"Global Average CFR ({global_cfr_pct:.2f}%)",
    )
    ax2.set_title("Highest Case Fatality Rates (>= 100K Cases)", fontsize=12.5, pad=10)
    ax2.set_xlabel("Case Fatality Rate (%)", fontsize=10.5)
    ax2.set_xlim(0, max_cfr * 1.18)
    ax2.grid(axis="y", visible=False)
    ax2.legend(loc="lower right", frameon=True, facecolor="white")
    _clean_spines(ax2)

    fig.suptitle(
        "COVID-19 Mortality Comparison: Absolute Death Toll vs. Case Fatality Rate",
        fontsize=14.5,
        fontweight="bold",
        y=1.01,
    )
    fig.tight_layout()

    return _save_and_close(fig, output_dir / "death_analysis.png", show=show)


def plot_monthly_trend(
    monthly_df: pd.DataFrame,
    peaks: dict[str, Any],
    output_dir: Path,
    show: bool = False,
) -> Path:
    """4. Monthly trend chart for global new confirmed cases and new deaths."""
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 8.5), sharex=True)

    x_labels = [
        f"{ym}*" if days < 28 else ym
        for ym, days in zip(monthly_df["YearMonth"], monthly_df["Days_Tracked"])
    ]
    x_pos = np.arange(len(x_labels))

    # Top subplot: Monthly New Confirmed Cases
    case_colors = [
        "#D32F2F" if ym == peaks["peak_month_cases"] else "#1E88E5"
        for ym in monthly_df["YearMonth"]
    ]
    ax1.bar(x_pos, monthly_df["Monthly_Confirmed"], color=case_colors, width=0.72, alpha=0.9)
    peak_c_idx = int(monthly_df["Monthly_Confirmed"].idxmax())
    ax1.annotate(
        f"Peak: {peaks['peak_month_cases_value'] / 1e6:.2f}M\n({peaks['peak_month_cases']})",
        xy=(peak_c_idx, peaks["peak_month_cases_value"]),
        xytext=(max(0, peak_c_idx - 5), peaks["peak_month_cases_value"] * 0.88),
        fontsize=9.5,
        fontweight="semibold",
        color="#7F0000",
        bbox={"boxstyle": "round,pad=0.3", "fc": "#FFF8E1", "ec": "#D32F2F"},
        arrowprops={"arrowstyle": "->", "color": "#D32F2F", "lw": 1.2},
    )
    ax1.set_title("Monthly New Confirmed Cases (Global)", fontsize=12.5, pad=8)
    ax1.set_ylabel("Monthly Confirmed Cases", fontsize=10.5)
    ax1.yaxis.set_major_formatter(mticker.FuncFormatter(_format_count))
    ax1.grid(axis="x", visible=False)
    _clean_spines(ax1)

    # Bottom subplot: Monthly New Deaths
    death_colors = [
        "#B71C1C" if ym == peaks["peak_month_deaths"] else "#FB8C00"
        for ym in monthly_df["YearMonth"]
    ]
    ax2.bar(x_pos, monthly_df["Monthly_Deaths"], color=death_colors, width=0.72, alpha=0.9)
    peak_d_idx = int(monthly_df["Monthly_Deaths"].idxmax())
    ax2.set_ylim(0, peaks["peak_month_deaths_value"] * 1.15)
    ax2.annotate(
        f"Peak: {peaks['peak_month_deaths_value'] / 1e3:.1f}K\n({peaks['peak_month_deaths']})",
        xy=(peak_d_idx, peaks["peak_month_deaths_value"]),
        xytext=(max(0, peak_d_idx - 5), peaks["peak_month_deaths_value"] * 0.92),
        fontsize=9.5,
        fontweight="semibold",
        color="#7F0000",
        bbox={"boxstyle": "round,pad=0.3", "fc": "#FFF8E1", "ec": "#B71C1C"},
        arrowprops={"arrowstyle": "->", "color": "#B71C1C", "lw": 1.2},
    )
    ax2.set_title("Monthly New Reported Deaths (Global)", fontsize=12.5, pad=8)
    ax2.set_xlabel("Month (* denotes partial month: Jan 2020 = 10 days, Apr 2022 = 16 days)", fontsize=10.5, labelpad=8)
    ax2.set_ylabel("Monthly Deaths", fontsize=10.5)
    ax2.yaxis.set_major_formatter(mticker.FuncFormatter(_format_count))
    ax2.set_xticks(x_pos)
    ax2.set_xticklabels(x_labels, rotation=45, ha="right", fontsize=9)
    ax2.grid(axis="x", visible=False)
    _clean_spines(ax2)

    fig.suptitle(
        "Global Monthly COVID-19 Pandemic Waves (Jan 2020 - Apr 2022)",
        fontsize=14.5,
        fontweight="bold",
        y=0.99,
    )
    fig.tight_layout()

    return _save_and_close(fig, output_dir / "monthly_trend.png", show=show)


def plot_cases_vs_deaths(
    country_summary: pd.DataFrame,
    correlations: dict[str, float],
    global_cfr_pct: float,
    output_dir: Path,
    show: bool = False,
) -> Path:
    """5. Confirmed cases versus deaths scatter plot across countries (log-log scale)."""
    plot_df = country_summary[
        (country_summary["Confirmed"] > 0) & (country_summary["Deaths"] > 0)
    ].copy()

    fig, ax = plt.subplots(figsize=(12, 7.5))

    scatter = ax.scatter(
        plot_df["Confirmed"],
        plot_df["Deaths"],
        c=plot_df["Death_Rate_Pct"].clip(upper=6.0),
        cmap="YlOrRd",
        s=np.clip(np.sqrt(plot_df["Confirmed"]) / 45, 25, 420),
        alpha=0.82,
        edgecolors="#374151",
        linewidth=0.6,
        zorder=3,
    )
    cbar = fig.colorbar(scatter, ax=ax, pad=0.02)
    cbar.set_label("Case Fatality Rate % (capped at 6% for scale)", fontsize=10)

    # Reference CFR diagonal lines
    x_line = np.logspace(np.log10(plot_df["Confirmed"].min()), np.log10(plot_df["Confirmed"].max() * 1.2), 200)
    for cfr_val, style, lbl in [
        (0.5, ":", "0.5% CFR"),
        (global_cfr_pct, "--", f"{global_cfr_pct:.2f}% Global Avg CFR"),
        (4.0, "-.", "4.0% CFR"),
    ]:
        ax.plot(x_line, x_line * (cfr_val / 100.0), linestyle=style, color="#4B5563", linewidth=1.2, alpha=0.8, label=lbl)

    # Label selected notable countries with custom offsets to avoid overlap
    label_offsets: dict[str, tuple[int, int]] = {
        "US": (-14, 16),
        "India": (12, -16),
        "Brazil": (-45, 16),
        "France": (-10, -28),
        "Germany": (16, -8),
        "United Kingdom": (-6, 22),
        "Russia": (-46, 16),
        "Korea, South": (12, -6),
        "Peru": (-48, -16),
        "Mexico": (-12, 26),
        "Yemen": (10, 8),
    }
    display_names: dict[str, str] = {"United Kingdom": "UK"}
    for country_name, (dx, dy) in label_offsets.items():
        row = plot_df[plot_df["Country"] == country_name]
        if not row.empty:
            x_val = float(row["Confirmed"].iloc[0])
            y_val = float(row["Deaths"].iloc[0])
            ax.annotate(
                display_names.get(country_name, country_name),
                xy=(x_val, y_val),
                xytext=(dx, dy),
                textcoords="offset points",
                fontsize=8.8,
                fontweight="semibold",
                color="#111827",
                arrowprops={"arrowstyle": "-", "color": "#6B7280", "lw": 0.7},
            )

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.xaxis.set_major_formatter(mticker.FuncFormatter(_format_count))
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(_format_count))

    corr_text = (
        f"Countries plotted: {len(plot_df)}\n"
        f"Pearson r (linear): {correlations['pearson_r']:.3f}\n"
        f"Pearson r (log10): {correlations['log10_pearson_r']:.3f}\n"
        f"Spearman rho: {correlations['spearman_rho']:.3f}"
    )
    ax.text(
        0.02,
        0.96,
        corr_text,
        transform=ax.transAxes,
        va="top",
        ha="left",
        fontsize=9.5,
        bbox={"boxstyle": "round,pad=0.4", "fc": "#F9FAFB", "ec": "#9CA3AF"},
    )

    ax.set_title(
        "Confirmed COVID-19 Cases vs. Total Deaths by Country (Log-Log Scale)",
        fontsize=14,
        pad=12,
    )
    ax.set_xlabel("Cumulative Confirmed Cases (log scale)", fontsize=11, labelpad=8)
    ax.set_ylabel("Cumulative Reported Deaths (log scale)", fontsize=11, labelpad=8)
    ax.legend(loc="lower right", frameon=True, facecolor="white")
    _clean_spines(ax)
    fig.tight_layout()

    return _save_and_close(fig, output_dir / "cases_vs_deaths.png", show=show)


def plot_country_comparison(
    top_6_ts: pd.DataFrame,
    output_dir: Path,
    show: bool = False,
) -> Path:
    """6. Country-wise cumulative confirmed case trajectories for top 6 countries."""
    latest_order = (
        top_6_ts.groupby("Country")["Confirmed"]
        .max()
        .sort_values(ascending=False)
        .index.tolist()
    )

    fig, ax = plt.subplots(figsize=(13, 6.8))
    palette = sns.color_palette("tab10", n_colors=len(latest_order))

    max_date = top_6_ts["Date"].max()
    for color, country in zip(palette, latest_order):
        cdf = top_6_ts[top_6_ts["Country"] == country]
        ax.plot(cdf["Date"], cdf["Confirmed"], label=country, color=color, linewidth=2.3)

        end_val = cdf.loc[cdf["Date"] == max_date, "Confirmed"].iloc[0]
        # Small vertical nudge if UK and Germany are close at the end
        y_offset = 0
        if country == "Germany":
            y_offset = 4
        elif country == "United Kingdom":
            y_offset = -5
        ax.annotate(
            f"{country} ({end_val / 1e6:.1f}M)",
            xy=(max_date, end_val),
            xytext=(6, y_offset),
            textcoords="offset points",
            va="center",
            fontsize=9,
            fontweight="semibold",
            color=color,
        )

    ax.set_title(
        "Cumulative COVID-19 Case Trajectories: Top 6 Most Affected Countries",
        fontsize=14,
        pad=14,
    )
    ax.set_xlabel("Date", fontsize=11, labelpad=8)
    ax.set_ylabel("Cumulative Confirmed Cases", fontsize=11, labelpad=8)
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(_format_count))
    tick_dates = pd.date_range(start="2020-04-01", end="2022-04-01", freq="3MS")
    ax.set_xticks(tick_dates)
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
    plt.setp(ax.get_xticklabels(), rotation=30, ha="right")
    ax.set_xlim(top_6_ts["Date"].min(), max_date + pd.Timedelta(days=105))
    ax.set_ylim(bottom=0)
    ax.legend(loc="upper left", frameon=True, facecolor="white")
    _clean_spines(ax)
    fig.tight_layout()

    return _save_and_close(fig, output_dir / "country_comparison.png", show=show)


def generate_all_charts(
    eda_results: dict[str, Any],
    output_dir: str | Path | None = None,
    show: bool = False,
) -> list[Path]:
    """Generate and save all six project charts into ``outputs/``."""
    configure_plot_style()
    target_dir = (
        Path(output_dir) if output_dir is not None else get_project_root() / "outputs"
    )

    saved_paths = [
        plot_daily_cases_trend(
            eda_results["daily_trends"],
            eda_results["peaks"],
            target_dir,
            show=show,
        ),
        plot_top_10_countries(
            eda_results["top_10_cases"],
            target_dir,
            show=show,
        ),
        plot_death_analysis(
            eda_results["top_10_deaths"],
            eda_results["top_10_cfr_major"],
            eda_results["global_summary"]["global_cfr_pct"],
            target_dir,
            show=show,
        ),
        plot_monthly_trend(
            eda_results["monthly_trends"],
            eda_results["peaks"],
            target_dir,
            show=show,
        ),
        plot_cases_vs_deaths(
            eda_results["country_summary"],
            eda_results["correlations"],
            eda_results["global_summary"]["global_cfr_pct"],
            target_dir,
            show=show,
        ),
        plot_country_comparison(
            eda_results["top_6_time_series"],
            target_dir,
            show=show,
        ),
    ]
    return saved_paths


if __name__ == "__main__":
    cleaned_df, _ = clean_covid_data()
    results = run_full_eda(cleaned_df)
    paths = generate_all_charts(results, show=False)
    print("Successfully generated charts:")
    for path in paths:
        print(f"  - {path}")
