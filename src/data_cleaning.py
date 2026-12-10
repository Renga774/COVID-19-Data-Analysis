"""
Data Loading and Cleaning Module for COVID-19 Data Analysis.

Loads the Johns Hopkins CSSE-derived global COVID-19 dataset, inspects schema
and data quality anomalies, cleans and standardizes records, derives daily
incremental metrics from cumulative counts, and returns an audit summary.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

REQUIRED_COLUMNS: tuple[str, ...] = (
    "Date",
    "Country",
    "Confirmed",
    "Recovered",
    "Deaths",
)

# Non-sovereign cruise ships, sporting events, and uninhabited region tracked
# separately in the raw JHU CSSE feed.
NON_COUNTRY_ENTITIES: tuple[str, ...] = (
    "Antarctica",
    "Diamond Princess",
    "MS Zaandam",
    "Summer Olympics 2020",
    "Winter Olympics 2022",
)

COUNTRY_NAME_MAP: dict[str, str] = {
    "Taiwan*": "Taiwan",
}

NUMERIC_COLUMNS: tuple[str, ...] = ("Confirmed", "Recovered", "Deaths")


def get_project_root() -> Path:
    """Return the root directory of the COVID-19 Data Analysis project."""
    return Path(__file__).resolve().parent.parent


def load_raw_data(csv_path: str | Path | None = None) -> pd.DataFrame:
    """
    Load the raw COVID-19 CSV file and validate its required schema.

    Parameters
    ----------
    csv_path : str | Path | None
        Optional custom path to the CSV file. Defaults to ``dataset/covid_data.csv``.

    Returns
    -------
    pd.DataFrame
        Raw COVID-19 DataFrame.
    """
    target_path = (
        Path(csv_path)
        if csv_path is not None
        else get_project_root() / "dataset" / "covid_data.csv"
    )

    if not target_path.exists():
        raise FileNotFoundError(
            f"Dataset not found at '{target_path}'. Please download "
            "countries-aggregated.csv from https://github.com/datasets/covid-19 "
            "and save it as 'dataset/covid_data.csv'."
        )

    df = pd.read_csv(target_path)
    missing_cols = [col for col in REQUIRED_COLUMNS if col not in df.columns]
    if missing_cols:
        raise ValueError(
            f"Dataset is missing required columns: {missing_cols}. "
            f"Found columns: {df.columns.tolist()}"
        )

    return df


def inspect_raw_data(df: pd.DataFrame) -> dict[str, Any]:
    """
    Inspect raw dataset shape, missing values, duplicates, and anomalies.

    Parameters
    ----------
    df : pd.DataFrame
        Raw DataFrame loaded from CSV.

    Returns
    -------
    dict[str, Any]
        Structured inspection metrics before cleaning.
    """
    parsed_dates = pd.to_datetime(df["Date"], errors="coerce")
    non_zero_rec_dates = parsed_dates[df["Recovered"] > 0]

    return {
        "raw_shape": df.shape,
        "columns": df.columns.tolist(),
        "dtypes": {col: str(dtype) for col, dtype in df.dtypes.items()},
        "missing_values": df.isna().sum().to_dict(),
        "invalid_date_rows": int(parsed_dates.isna().sum()),
        "exact_duplicate_rows": int(df.duplicated().sum()),
        "date_country_duplicate_rows": int(
            df.duplicated(subset=["Date", "Country"]).sum()
        ),
        "raw_unique_countries": int(df["Country"].nunique()),
        "negative_cumulative_counts": {
            col: int((df[col] < 0).sum()) for col in NUMERIC_COLUMNS
        },
        "deaths_gt_confirmed_rows": int((df["Deaths"] > df["Confirmed"]).sum()),
        "recovered_gt_confirmed_rows": int((df["Recovered"] > df["Confirmed"]).sum()),
        "non_country_entities_found": sorted(
            [
                entity
                for entity in df["Country"].astype(str).str.strip().unique()
                if entity in NON_COUNTRY_ENTITIES
            ]
        ),
        "last_nonzero_recovery_date": (
            str(non_zero_rec_dates.max().date())
            if not non_zero_rec_dates.empty
            else None
        ),
    }


def clean_covid_data(
    csv_path: str | Path | None = None,
    exclude_non_countries: bool = True,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """
    Load and clean the COVID-19 dataset with full audit logging.

    Cleaning steps:
    1. Load CSV and capture raw inspection metrics.
    2. Strip whitespace and standardize country names (e.g., ``Taiwan*`` -> ``Taiwan``).
    3. Convert ``Date`` to ``datetime64[ns]`` and drop rows with invalid dates/countries.
    4. Convert numeric metrics safely, forward-filling any mid-series cumulative gaps.
    5. Remove duplicate ``(Date, Country)`` records.
    6. Enforce non-negative integer types for cumulative counts.
    7. Optionally remove non-sovereign cruise/event/uninhabited entries.
    8. Sort chronologically by country and compute daily incremental metrics,
       clipping retrospective negative data corrections at 0 while recording them.
    9. Derive calendar helper columns (``Year``, ``Month``, ``YearMonth``).

    Parameters
    ----------
    csv_path : str | Path | None
        Optional custom path to the CSV file.
    exclude_non_countries : bool
        Whether to exclude the 5 non-country entities from analysis.

    Returns
    -------
    tuple[pd.DataFrame, dict[str, Any]]
        Cleaned DataFrame and detailed cleaning report dictionary.
    """
    raw_df = load_raw_data(csv_path)
    report: dict[str, Any] = inspect_raw_data(raw_df)

    df = raw_df.copy()

    # Step 1: Standardize Country names
    df["Country"] = df["Country"].astype(str).str.strip().replace(COUNTRY_NAME_MAP)
    df.loc[df["Country"].isin(["", "nan", "None"]), "Country"] = pd.NA

    # Step 2: Parse Date column and drop unparseable Date / missing Country rows
    df["Date"] = pd.to_datetime(df["Date"], format="%Y-%m-%d", errors="coerce")
    rows_before_drop = len(df)
    df = df.dropna(subset=["Date", "Country"]).copy()
    report["dropped_missing_key_rows"] = rows_before_drop - len(df)

    # Step 3: Ensure numeric columns are valid numbers; forward-fill per country if needed
    for col in NUMERIC_COLUMNS:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df = df.sort_values(["Country", "Date"]).reset_index(drop=True)
    imputed_counts: dict[str, int] = {}
    for col in NUMERIC_COLUMNS:
        null_count = int(df[col].isna().sum())
        imputed_counts[col] = null_count
        if null_count > 0:
            # Cumulative counts can safely forward-fill within each country before zero-filling
            df[col] = df.groupby("Country")[col].ffill().fillna(0)
    report["imputed_numeric_values"] = imputed_counts

    # Step 4: Remove duplicate (Date, Country) entries, keeping the latest record
    rows_before_dedup = len(df)
    df = df.drop_duplicates(subset=["Date", "Country"], keep="last").copy()
    report["removed_duplicate_rows"] = rows_before_dedup - len(df)

    # Step 5: Enforce non-negative integer cumulative types
    for col in NUMERIC_COLUMNS:
        df[col] = df[col].clip(lower=0).round().astype(np.int64)

    # Step 6: Exclude non-country entities while preserving their totals in the audit log
    excluded_mask = df["Country"].isin(NON_COUNTRY_ENTITIES)
    excluded_df = df[excluded_mask]
    if not excluded_df.empty:
        latest_excluded = excluded_df[excluded_df["Date"] == excluded_df["Date"].max()]
        report["excluded_entities_summary"] = latest_excluded[
            ["Country", "Confirmed", "Deaths"]
        ].to_dict(orient="records")
        report["excluded_rows_count"] = int(excluded_mask.sum())
    else:
        report["excluded_entities_summary"] = []
        report["excluded_rows_count"] = 0

    if exclude_non_countries:
        df = df[~excluded_mask].copy()

    df = df.sort_values(["Country", "Date"]).reset_index(drop=True)

    # Step 7: Compute daily new cases/deaths from cumulative series
    # First day per country uses that day's cumulative count as its initial daily change.
    df["Daily_Confirmed_Raw"] = (
        df.groupby("Country")["Confirmed"].diff().fillna(df["Confirmed"]).astype(np.int64)
    )
    df["Daily_Deaths_Raw"] = (
        df.groupby("Country")["Deaths"].diff().fillna(df["Deaths"]).astype(np.int64)
    )

    neg_cases_mask = df["Daily_Confirmed_Raw"] < 0
    neg_deaths_mask = df["Daily_Deaths_Raw"] < 0
    report["negative_daily_confirmed_rows"] = int(neg_cases_mask.sum())
    report["negative_daily_confirmed_sum"] = int(
        df.loc[neg_cases_mask, "Daily_Confirmed_Raw"].sum()
    )
    report["negative_daily_deaths_rows"] = int(neg_deaths_mask.sum())
    report["negative_daily_deaths_sum"] = int(
        df.loc[neg_deaths_mask, "Daily_Deaths_Raw"].sum()
    )

    # Clip negative retrospective audit adjustments to 0 for daily/monthly incidence charts
    df["Daily_Confirmed"] = df["Daily_Confirmed_Raw"].clip(lower=0)
    df["Daily_Deaths"] = df["Daily_Deaths_Raw"].clip(lower=0)

    # Step 8: Track recovery reporting discontinuation (global cutoff after 2021-08-04)
    rec_by_date = df.groupby("Date")["Recovered"].sum()
    zero_rec_dates = rec_by_date[rec_by_date == 0]
    report["post_cutoff_zero_recovery_dates"] = int(len(zero_rec_dates))

    # Step 9: Add calendar helper columns for monthly and annual aggregations
    df["Year"] = df["Date"].dt.year
    df["Month"] = df["Date"].dt.month
    df["YearMonth"] = df["Date"].dt.to_period("M").astype(str)

    report["clean_shape"] = df.shape
    report["clean_unique_countries"] = int(df["Country"].nunique())
    report["date_min"] = str(df["Date"].min().date())
    report["date_max"] = str(df["Date"].max().date())
    report["unique_dates"] = int(df["Date"].nunique())

    return df, report


def print_cleaning_summary(raw_df: pd.DataFrame, clean_df: pd.DataFrame, report: dict[str, Any]) -> None:
    """Print a readable step-by-step summary of dataset inspection and cleaning."""
    print("=" * 72)
    print("COVID-19 DATA CLEANING SUMMARY")
    print("=" * 72)
    print(f"Raw shape                 : {report['raw_shape'][0]:,} rows x {report['raw_shape'][1]} columns")
    print(f"Columns                   : {report['columns']}")
    print("\nFirst 5 rows (raw):")
    print(raw_df.head(5).to_string(index=False))

    print("\nData Quality Checks:")
    print(f"  Missing values (raw)    : {report['missing_values']}")
    print(f"  Exact duplicate rows    : {report['exact_duplicate_rows']}")
    print(f"  (Date, Country) dupes   : {report['date_country_duplicate_rows']}")
    print(f"  Deaths > Confirmed rows : {report['deaths_gt_confirmed_rows']} (reporting lag anomaly)")
    print(f"  Recov. > Confirmed rows : {report['recovered_gt_confirmed_rows']} (reporting timing anomaly)")
    print(f"  Negative daily cases    : {report['negative_daily_confirmed_rows']} rows "
          f"(sum={report['negative_daily_confirmed_sum']:,}, clipped at 0 for trend plots)")
    print(f"  Negative daily deaths   : {report['negative_daily_deaths_rows']} rows "
          f"(sum={report['negative_daily_deaths_sum']:,}, clipped at 0 for trend plots)")
    print(f"  Last nonzero recov date : {report['last_nonzero_recovery_date']} "
          f"({report['post_cutoff_zero_recovery_dates']} subsequent dates have 0 tracked recoveries)")
    print(f"  Excluded non-countries  : {report['excluded_rows_count']:,} rows across "
          f"{len(report['excluded_entities_summary'])} entities")
    for item in report["excluded_entities_summary"]:
        print(f"    - {item['Country']}: {item['Confirmed']:,} confirmed, {item['Deaths']:,} deaths")

    print("\nCleaned Dataset Overview:")
    print(f"  Clean shape             : {report['clean_shape'][0]:,} rows x {report['clean_shape'][1]} columns")
    print(f"  Countries / territories : {report['clean_unique_countries']}")
    print(f"  Date coverage           : {report['date_min']} to {report['date_max']} ({report['unique_dates']} days)")
    print("=" * 72)


if __name__ == "__main__":
    raw_preview = load_raw_data()
    cleaned_df, audit_report = clean_covid_data()
    print_cleaning_summary(raw_preview, cleaned_df, audit_report)
