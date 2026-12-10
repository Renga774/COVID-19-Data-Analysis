"""
Exploratory Data Analysis (EDA) Module for COVID-19 Data Analysis.

Computes global KPIs, country-level rankings, Case Fatality Rates (CFR),
daily and monthly pandemic wave trends, and correlation metrics on the
cleaned COVID-19 dataset.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

try:
    from src.data_cleaning import clean_covid_data, load_raw_data, print_cleaning_summary
except ImportError:
    from data_cleaning import clean_covid_data, load_raw_data, print_cleaning_summary


RECOVERY_TRACKING_CUTOFF = pd.Timestamp("2021-08-04")


def compute_global_summary(df: pd.DataFrame) -> dict[str, Any]:
    """
    Compute global cumulative COVID-19 totals and recovery-cutoff metrics.

    Note: Because ``Confirmed`` and ``Deaths`` are cumulative columns, totals
    must be taken from the latest date snapshot rather than summed across all days.
    """
    latest_date = df["Date"].max()
    latest_df = df[df["Date"] == latest_date]

    total_confirmed = int(latest_df["Confirmed"].sum())
    total_deaths = int(latest_df["Deaths"].sum())
    global_cfr_pct = (
        round((total_deaths / total_confirmed) * 100.0, 2) if total_confirmed > 0 else 0.0
    )

    # Evaluate recoveries on the last date global recovery tracking was active
    cutoff_date = min(RECOVERY_TRACKING_CUTOFF, latest_date)
    cutoff_df = df[df["Date"] == cutoff_date]
    confirmed_at_cutoff = int(cutoff_df["Confirmed"].sum())
    recovered_at_cutoff = int(cutoff_df["Recovered"].sum())
    deaths_at_cutoff = int(cutoff_df["Deaths"].sum())
    recovery_rate_at_cutoff = (
        round((recovered_at_cutoff / confirmed_at_cutoff) * 100.0, 2)
        if confirmed_at_cutoff > 0
        else 0.0
    )

    return {
        "start_date": str(df["Date"].min().date()),
        "end_date": str(latest_date.date()),
        "total_days": int(df["Date"].nunique()),
        "num_countries": int(df["Country"].nunique()),
        "total_confirmed": total_confirmed,
        "total_deaths": total_deaths,
        "global_cfr_pct": global_cfr_pct,
        "recovery_cutoff_date": str(cutoff_date.date()),
        "confirmed_at_recovery_cutoff": confirmed_at_cutoff,
        "total_recovered_at_cutoff": recovered_at_cutoff,
        "deaths_at_recovery_cutoff": deaths_at_cutoff,
        "recovery_rate_at_cutoff_pct": recovery_rate_at_cutoff,
    }


def get_country_summary(df: pd.DataFrame) -> pd.DataFrame:
    """
    Build a country-level summary table using the latest cumulative snapshot.
    """
    latest_date = df["Date"].max()
    country_df = (
        df[df["Date"] == latest_date][["Country", "Confirmed", "Deaths"]]
        .copy()
        .sort_values("Confirmed", ascending=False)
        .reset_index(drop=True)
    )

    global_confirmed = country_df["Confirmed"].sum()
    global_deaths = country_df["Deaths"].sum()

    country_df["Death_Rate_Pct"] = np.where(
        country_df["Confirmed"] > 0,
        (country_df["Deaths"] / country_df["Confirmed"]) * 100.0,
        0.0,
    )
    country_df["Share_Global_Cases_Pct"] = (
        (country_df["Confirmed"] / global_confirmed) * 100.0
        if global_confirmed > 0
        else 0.0
    )
    country_df["Share_Global_Deaths_Pct"] = (
        (country_df["Deaths"] / global_deaths) * 100.0
        if global_deaths > 0
        else 0.0
    )
    return country_df


def get_top_countries(
    country_df: pd.DataFrame,
    metric: str = "Confirmed",
    n: int = 10,
    min_confirmed: int = 0,
) -> pd.DataFrame:
    """
    Return the top N countries ranked by a specified metric.

    Parameters
    ----------
    country_df : pd.DataFrame
        Output of :func:`get_country_summary`.
    metric : str
        Column to rank by (e.g., ``Confirmed``, ``Deaths``, ``Death_Rate_Pct``).
    n : int
        Number of top countries to return.
    min_confirmed : int
        Optional minimum confirmed-case threshold (useful for reliable CFR comparisons).
    """
    if metric not in country_df.columns:
        raise ValueError(f"Invalid metric '{metric}'. Available: {country_df.columns.tolist()}")

    filtered = country_df[country_df["Confirmed"] >= min_confirmed]
    return filtered.sort_values(metric, ascending=False).head(n).reset_index(drop=True)


def get_daily_trends(df: pd.DataFrame) -> pd.DataFrame:
    """
    Aggregate global daily cumulative totals, daily new cases/deaths,
    7-day rolling averages, and cumulative death rate over time.
    """
    daily_df = (
        df.groupby("Date", as_index=False)[
            ["Confirmed", "Deaths", "Daily_Confirmed", "Daily_Deaths"]
        ]
        .sum()
        .sort_values("Date")
        .reset_index(drop=True)
    )

    daily_df["Cases_7d_Avg"] = daily_df["Daily_Confirmed"].rolling(window=7, min_periods=1).mean()
    daily_df["Deaths_7d_Avg"] = daily_df["Daily_Deaths"].rolling(window=7, min_periods=1).mean()
    daily_df["Cumulative_CFR_Pct"] = np.where(
        daily_df["Confirmed"] > 0,
        (daily_df["Deaths"] / daily_df["Confirmed"]) * 100.0,
        0.0,
    )
    return daily_df


def get_monthly_trends(df: pd.DataFrame) -> pd.DataFrame:
    """
    Aggregate monthly new confirmed cases, monthly new deaths,
    month-over-month percentage changes, and end-of-month cumulative totals.
    """
    monthly_df = (
        df.groupby("YearMonth", as_index=False)
        .agg(
            Monthly_Confirmed=("Daily_Confirmed", "sum"),
            Monthly_Deaths=("Daily_Deaths", "sum"),
            Days_Tracked=("Date", "nunique"),
        )
        .sort_values("YearMonth")
        .reset_index(drop=True)
    )

    # End-of-month global cumulative figures for tracking cumulative growth
    eom_cumulative = (
        df.groupby(["YearMonth", "Date"], as_index=False)[["Confirmed", "Deaths"]]
        .sum()
        .sort_values("Date")
        .groupby("YearMonth", as_index=False)
        .last()[["YearMonth", "Confirmed", "Deaths"]]
        .rename(
            columns={
                "Confirmed": "EOM_Cumulative_Confirmed",
                "Deaths": "EOM_Cumulative_Deaths",
            }
        )
    )

    monthly_df = monthly_df.merge(eom_cumulative, on="YearMonth", how="left")
    monthly_df["MoM_Cases_Growth_Pct"] = monthly_df["Monthly_Confirmed"].pct_change() * 100.0
    monthly_df["MoM_Deaths_Growth_Pct"] = monthly_df["Monthly_Deaths"].pct_change() * 100.0
    monthly_df["Monthly_CFR_Pct"] = np.where(
        monthly_df["Monthly_Confirmed"] > 0,
        (monthly_df["Monthly_Deaths"] / monthly_df["Monthly_Confirmed"]) * 100.0,
        0.0,
    )
    return monthly_df


def get_country_time_series(
    df: pd.DataFrame,
    countries: list[str] | None = None,
    top_n: int = 6,
) -> pd.DataFrame:
    """
    Extract time-series trajectories for selected countries (default: top N by cases).
    """
    if countries is None:
        country_df = get_country_summary(df)
        countries = get_top_countries(country_df, metric="Confirmed", n=top_n)["Country"].tolist()

    subset = (
        df[df["Country"].isin(countries)]
        .sort_values(["Country", "Date"])
        .copy()
    )
    subset["Cases_7d_Avg"] = (
        subset.groupby("Country")["Daily_Confirmed"]
        .transform(lambda s: s.rolling(window=7, min_periods=1).mean())
    )
    return subset


def run_full_eda(df: pd.DataFrame) -> dict[str, Any]:
    """
    Execute the full EDA pipeline and return all summaries, tables, and peak stats.
    """
    global_summary = compute_global_summary(df)
    country_summary = get_country_summary(df)
    top_10_cases = get_top_countries(country_summary, metric="Confirmed", n=10)
    top_10_deaths = get_top_countries(country_summary, metric="Deaths", n=10)
    top_10_cfr_major = get_top_countries(
        country_summary, metric="Death_Rate_Pct", n=10, min_confirmed=100_000
    )
    daily_trends = get_daily_trends(df)
    monthly_trends = get_monthly_trends(df)
    top_6_ts = get_country_time_series(df, top_n=6)

    # Peak metrics
    peak_daily_cases_row = daily_trends.loc[daily_trends["Daily_Confirmed"].idxmax()]
    peak_7d_cases_row = daily_trends.loc[daily_trends["Cases_7d_Avg"].idxmax()]
    peak_daily_deaths_row = daily_trends.loc[daily_trends["Daily_Deaths"].idxmax()]
    peak_7d_deaths_row = daily_trends.loc[daily_trends["Deaths_7d_Avg"].idxmax()]
    peak_month_cases_row = monthly_trends.loc[monthly_trends["Monthly_Confirmed"].idxmax()]
    peak_month_deaths_row = monthly_trends.loc[monthly_trends["Monthly_Deaths"].idxmax()]

    # Correlation between Confirmed and Deaths across countries (linear & log10)
    nonzero_countries = country_summary[
        (country_summary["Confirmed"] > 0) & (country_summary["Deaths"] > 0)
    ]
    pearson_r = float(country_summary["Confirmed"].corr(country_summary["Deaths"], method="pearson"))
    spearman_rho = float(country_summary["Confirmed"].corr(country_summary["Deaths"], method="spearman"))
    log_pearson_r = float(
        np.log10(nonzero_countries["Confirmed"]).corr(np.log10(nonzero_countries["Deaths"]))
    )

    # Year-by-year incremental breakdown
    yearly_summary = (
        df.groupby("Year", as_index=False)
        .agg(
            New_Confirmed=("Daily_Confirmed", "sum"),
            New_Deaths=("Daily_Deaths", "sum"),
            Days_Tracked=("Date", "nunique"),
        )
        .sort_values("Year")
        .reset_index(drop=True)
    )
    yearly_summary["Annual_CFR_Pct"] = np.where(
        yearly_summary["New_Confirmed"] > 0,
        (yearly_summary["New_Deaths"] / yearly_summary["New_Confirmed"]) * 100.0,
        0.0,
    )

    return {
        "global_summary": global_summary,
        "country_summary": country_summary,
        "top_10_cases": top_10_cases,
        "top_10_deaths": top_10_deaths,
        "top_10_cfr_major": top_10_cfr_major,
        "daily_trends": daily_trends,
        "monthly_trends": monthly_trends,
        "yearly_summary": yearly_summary,
        "top_6_time_series": top_6_ts,
        "peaks": {
            "peak_daily_cases_date": str(peak_daily_cases_row["Date"].date()),
            "peak_daily_cases_value": int(peak_daily_cases_row["Daily_Confirmed"]),
            "peak_7d_cases_date": str(peak_7d_cases_row["Date"].date()),
            "peak_7d_cases_value": round(float(peak_7d_cases_row["Cases_7d_Avg"]), 2),
            "peak_daily_deaths_date": str(peak_daily_deaths_row["Date"].date()),
            "peak_daily_deaths_value": int(peak_daily_deaths_row["Daily_Deaths"]),
            "peak_7d_deaths_date": str(peak_7d_deaths_row["Date"].date()),
            "peak_7d_deaths_value": round(float(peak_7d_deaths_row["Deaths_7d_Avg"]), 2),
            "peak_month_cases": str(peak_month_cases_row["YearMonth"]),
            "peak_month_cases_value": int(peak_month_cases_row["Monthly_Confirmed"]),
            "peak_month_deaths": str(peak_month_deaths_row["YearMonth"]),
            "peak_month_deaths_value": int(peak_month_deaths_row["Monthly_Deaths"]),
        },
        "correlations": {
            "pearson_r": round(pearson_r, 4),
            "spearman_rho": round(spearman_rho, 4),
            "log10_pearson_r": round(log_pearson_r, 4),
        },
    }


def print_eda_report(results: dict[str, Any]) -> None:
    """Print formatted EDA metrics, rankings, trends, and findings to stdout."""
    gs = results["global_summary"]
    peaks = results["peaks"]
    corr = results["correlations"]

    print("\n" + "=" * 72)
    print("COVID-19 EXPLORATORY DATA ANALYSIS (EDA) REPORT")
    print("=" * 72)
    print(f"Analysis Window           : {gs['start_date']} to {gs['end_date']} ({gs['total_days']} days)")
    print(f"Countries / Territories   : {gs['num_countries']}")
    print(f"Total Confirmed Cases     : {gs['total_confirmed']:,}")
    print(f"Total Reported Deaths     : {gs['total_deaths']:,}")
    print(f"Global Case Fatality Rate : {gs['global_cfr_pct']:.2f}%")
    print(
        f"Tracked Recoveries ({gs['recovery_cutoff_date']}): {gs['total_recovered_at_cutoff']:,} "
        f"({gs['recovery_rate_at_cutoff_pct']:.2f}% of {gs['confirmed_at_recovery_cutoff']:,} "
        f"cases at cutoff; global recovery tracking ended after this date)"
    )

    print("\n--- Peak Pandemic Milestones ---")
    print(f"Peak Daily New Cases      : {peaks['peak_daily_cases_value']:,} on {peaks['peak_daily_cases_date']}")
    print(f"Peak 7-Day Avg Cases      : {peaks['peak_7d_cases_value']:,.2f} on {peaks['peak_7d_cases_date']}")
    print(f"Peak Daily New Deaths     : {peaks['peak_daily_deaths_value']:,} on {peaks['peak_daily_deaths_date']}")
    print(f"Peak 7-Day Avg Deaths     : {peaks['peak_7d_deaths_value']:,.2f} on {peaks['peak_7d_deaths_date']}")
    print(f"Peak Monthly Cases        : {peaks['peak_month_cases_value']:,} in {peaks['peak_month_cases']}")
    print(f"Peak Monthly Deaths       : {peaks['peak_month_deaths_value']:,} in {peaks['peak_month_deaths']}")

    print("\n--- Top 10 Countries by Confirmed Cases ---")
    top_c = results["top_10_cases"].copy()
    top_c["Death_Rate_Pct"] = top_c["Death_Rate_Pct"].map(lambda x: f"{x:.2f}%")
    top_c["Share_Global_Cases_Pct"] = top_c["Share_Global_Cases_Pct"].map(lambda x: f"{x:.2f}%")
    print(top_c[["Country", "Confirmed", "Deaths", "Death_Rate_Pct", "Share_Global_Cases_Pct"]].to_string(index=False))

    print("\n--- Top 10 Countries by Total Deaths ---")
    top_d = results["top_10_deaths"].copy()
    top_d["Death_Rate_Pct"] = top_d["Death_Rate_Pct"].map(lambda x: f"{x:.2f}%")
    top_d["Share_Global_Deaths_Pct"] = top_d["Share_Global_Deaths_Pct"].map(lambda x: f"{x:.2f}%")
    print(top_d[["Country", "Confirmed", "Deaths", "Death_Rate_Pct", "Share_Global_Deaths_Pct"]].to_string(index=False))

    print("\n--- Top 10 Countries by Case Fatality Rate (>= 100,000 Confirmed Cases) ---")
    top_cfr = results["top_10_cfr_major"].copy()
    top_cfr["Death_Rate_Pct"] = top_cfr["Death_Rate_Pct"].map(lambda x: f"{x:.2f}%")
    print(top_cfr[["Country", "Confirmed", "Deaths", "Death_Rate_Pct"]].to_string(index=False))

    print("\n--- Yearly Pandemic Breakdown ---")
    yr = results["yearly_summary"].copy()
    yr["Annual_CFR_Pct"] = yr["Annual_CFR_Pct"].map(lambda x: f"{x:.2f}%")
    print(yr.to_string(index=False))

    print("\n--- Country-Level Cases vs. Deaths Correlation ---")
    print(f"Pearson r (linear)        : {corr['pearson_r']:.4f}")
    print(f"Pearson r (log10)         : {corr['log10_pearson_r']:.4f}")
    print(f"Spearman rho              : {corr['spearman_rho']:.4f}")
    print("=" * 72)


if __name__ == "__main__":
    raw_df = load_raw_data()
    cleaned_df, cleaning_report = clean_covid_data()
    print_cleaning_summary(raw_df, cleaned_df, cleaning_report)
    eda_results = run_full_eda(cleaned_df)
    print_eda_report(eda_results)
