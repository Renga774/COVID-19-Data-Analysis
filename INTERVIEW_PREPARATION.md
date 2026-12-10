# COVID-19 Data Analysis — Technical Interview Preparation Guide

This guide equips a B.Tech Computer Science student to present and defend the **COVID-19 Data Analysis** project confidently in Software Engineering and Data Analyst technical interviews.

---

## 1. Two-Minute Project Explanation (Elevator Pitch)

> "For my portfolio project, I built an end-to-end **COVID-19 Data Analysis** pipeline in Python using Pandas, NumPy, Matplotlib, Seaborn, and Jupyter Notebook on a genuine global dataset sourced from Johns Hopkins University CSSE (`161,568` daily records spanning `2020-01-22` to `2022-04-16`).
>
> Rather than treating the CSV as clean out of the box, I structured the codebase into modular layers—`data_cleaning.py`, `analysis.py`, and `visualization.py`—backed by an interactive walkthrough notebook (`covid_analysis.ipynb`). During data auditing, I uncovered several real-world pitfalls: cumulative metrics cannot be naively summed across dates, `5` entries in the country column were actually cruise ships, sporting events, or Antarctica (`Diamond Princess`, `MS Zaandam`, `Summer Olympics 2020`, `Winter Olympics 2022`, `Antarctica`), global recovery tracking stopped after August 4, 2021, and retrospective health-ministry revisions caused over 100 negative daily case diffs.
>
> I standardized country names, filtered non-country entities while preserving an audit log, derived daily incidence with `groupby('Country').diff()`, smoothed weekend reporting noise using 7-day rolling averages, and computed country rankings and Case Fatality Rates (CFR). Across `193` countries and territories, the analysis tracks `504.15M` confirmed cases and `6.20M` deaths (`1.23%` global CFR), highlights how Omicron drove a `90.22M`-case peak in January 2022 even as annual CFR fell from `2.24%` in 2020 to `0.35%` in early 2022, and exports six 300-DPI analytical visualizations."

---

## 2. Complete Project Workflow (Step by Step)

1. **Problem Framing:** Defined core epidemiological KPIs—cumulative totals, country shares, Case Fatality Rate (`Deaths / Confirmed * 100`), daily/monthly waves, and case-death correlation.
2. **Dataset Acquisition:** Downloaded `countries-aggregated.csv` from `datasets/covid-19` (upstream: Johns Hopkins University CSSE) into `dataset/covid_data.csv` and documented its ODC-PDDL / CC BY 4.0 licensing and frozen snapshot boundary (`2022-04-16`).
3. **Raw Data Audit (`inspect_raw_data`):** Checked dataset shape (`161,568 x 5`), column types, nulls, `(Date, Country)` duplicates, logical violations (`Deaths > Confirmed`, `Recovered > Confirmed`), recovery tracking cutoff (`2021-08-04`), and non-sovereign labels.
4. **Data Cleaning & Feature Engineering (`clean_covid_data`):** Parsed `Date` as `datetime64[ns]`, stripped whitespace, mapped `Taiwan*` -> `Taiwan`, excluded the 5 non-country entries (`4,080` rows), sorted chronologically by `["Country", "Date"]`, derived `Daily_Confirmed` and `Daily_Deaths` via grouped `diff()`, clipped retrospective negative audit drops at `0` for trend plotting, and created `Year`, `Month`, and `YearMonth` features (`157,488 x 12` clean rows).
5. **Exploratory Data Analysis (`run_full_eda`):** Computed latest-date global KPIs, recovery cutoff stats, country rankings (`Top 10 Cases`, `Top 10 Deaths`, `Top 10 CFR >= 100K cases`), daily 7-day rolling averages, monthly MoM growth, yearly CFR shifts, and Pearson/Spearman correlations.
6. **Data Visualization (`generate_all_charts`):** Generated six high-resolution charts into `outputs/` with custom number formatting (`M`/`K`), non-overlapping annotations, and clean spines.
7. **Notebook & Documentation:** Executed `notebooks/covid_analysis.ipynb` end-to-end via `nbconvert` and documented verified numbers, limitations, and Windows setup steps in `README.md`.

---

## 3. Data Cleaning Explanations

| Operation | Implementation in `src/data_cleaning.py` | Why It Matters |
| :--- | :--- | :--- |
| Schema validation | `REQUIRED_COLUMNS` check in `load_raw_data()` | Fails fast with a clear `ValueError` if an unexpected CSV schema is loaded. |
| Country standardization | `.str.strip().replace({"Taiwan*": "Taiwan"})` | Prevents trailing whitespace mismatches and removes JHU footnote asterisks. |
| Datetime conversion | `pd.to_datetime(df["Date"], format="%Y-%m-%d", errors="coerce")` | Converts raw `object` strings into true `datetime64[ns]` for sorting, `.dt.year`, `.dt.to_period("M")`, and time-series plotting. |
| Missing value handling | `dropna(subset=["Date", "Country"])`, numeric coercion + `groupby("Country").ffill().fillna(0)` | Although the raw snapshot has `0` explicit NaNs, forward-filling cumulative series makes the pipeline resilient if new/incomplete CSV snapshots are supplied. |
| Deduplication | `drop_duplicates(subset=["Date", "Country"], keep="last")` | Guarantees a unique `(Date, Country)` primary key so country sums never double-count. |
| Non-country filtering | Filtered `Antarctica`, `Diamond Princess`, `MS Zaandam`, `Summer Olympics 2020`, `Winter Olympics 2022` | Keeps country comparisons strictly focused on `193` nations/territories while logging exact excluded totals (`2,132` cases, `15` deaths). |
| Cumulative -> Daily diff | `df.groupby("Country")["Confirmed"].diff().fillna(df["Confirmed"])` | Isolates daily new incidence per country; `.groupby("Country")` prevents subtracting Zimbabwe's previous day from the next country alphabetically! |
| Negative diff clipping | `Daily_Confirmed_Raw.clip(lower=0)` | Records `101` negative case adjustments (`-663,553`) and `140` negative death adjustments (`-5,919`) caused by retrospective national audits, while keeping daily bar/line charts non-negative. |
| Logical anomaly check | Logged `Deaths > Confirmed` (`1` row: Sudan `2020-03-13`) and `Recovered > Confirmed` (`25` rows) | Preserves raw integrity without fabricating data while explaining reporting-lag edge cases. |

---

## 4. Exploratory Data Analysis (EDA) Explanations

- **Latest Snapshot Aggregation (`compute_global_summary`):** Since `Confirmed` and `Deaths` are cumulative columns, summing all `157,488` rows would count every case hundreds of times. Filtering `df["Date"] == df["Date"].max()` yields exact cumulative global totals (`504,153,327` cases and `6,197,144` deaths across `193` countries).
- **Recovery Cutoff Analysis:** Tracking stopped globally after `2021-08-04` (leaving `255` trailing dates at `0`). Evaluating recoveries specifically on `2021-08-04` gives an honest snapshot (`130,898,355` recoveries out of `200,756,997` cases = `65.20%`) instead of reporting a misleading `0%` global recovery rate in 2022.
- **Thresholded CFR (`get_top_countries(..., min_confirmed=100_000)`):** Small denominators distort fatality rates (e.g., `Yemen` had `18.18%` CFR on `11,817` cases due to extreme under-testing). Applying a `>= 100,000` confirmed case threshold highlights high-burden nations more reliably (`Peru 5.98%`, `Mexico 5.66%`, `Egypt 4.79%`).
- **7-Day Rolling Averages (`rolling(window=7, min_periods=1).mean()`):** Health agencies report fewer cases on weekends and release catch-up batches on Tuesdays/Wednesdays. A 7-day moving average removes intra-week seasonality and dampens single-day backlog spikes (such as Ecuador's `+8,786` death audit on `2021-07-20`).
- **Correlation Analysis (`run_full_eda`):** Computed linear Pearson `r` (`0.9059`), log-transformed `log10` Pearson `r` (`0.9165`), and rank-based Spearman `rho` (`0.9236`) because country case counts span orders of magnitude (from `1` case in Micronesia to `80.6M` in the US).

---

## 5. Visualization Explanations

| Chart File | Chart Type | Analytical Purpose & Design Choice |
| :--- | :--- | :--- |
| `outputs/cases_trend.png` | Shaded daily series + 7-day rolling line | Shows raw day-to-day volatility alongside the smoothed wave curve and annotates the `2022-01-24` Omicron peak (`3.44M/day` avg). |
| `outputs/top_10_countries.png` | Horizontal bar chart | Horizontal bars keep country names readable and provide space at bar ends for both exact millions (`80.63M`) and global share (`16.0%`). |
| `outputs/death_analysis.png` | Dual horizontal bar subplots | Separates absolute mortality (`US 988,609`) from relative lethality (`Peru 5.98% CFR`) with a vertical benchmark at `1.23%` global CFR. |
| `outputs/monthly_trend.png` | Stacked bar charts (`Cases` & `Deaths`) | Reveals wave decoupling: cases peaked in `2022-01` (`90.22M`), whereas deaths peaked a year earlier in `2021-01` (`417.4K`); marks partial months (`*`). |
| `outputs/cases_vs_deaths.png` | Log-log bubble scatter + CFR reference lines | Log-log scaling fits countries spanning 7 orders of magnitude; diagonal `0.5%`, `1.23%`, and `4.0%` CFR lines immediately expose high/low-CFR outliers. |
| `outputs/country_comparison.png` | Multi-line trajectory plot | Compares cumulative slopes for the top 6 countries with direct end-of-line labels to reduce eye-tracking back to the legend. |

---

## 6. Python and Pandas Concepts Used

- **`pathlib.Path` & Cross-Platform Paths:** `Path(__file__).resolve().parent.parent` ensures all file reads/writes work seamlessly on Windows (`\` vs `/`) regardless of current working directory.
- **Type Hints & Clean Interfaces:** Uses `tuple[pd.DataFrame, dict[str, Any]]`, `str | Path | None`, and descriptive docstrings for maintainable APIs.
- **Vectorized Operations (`np.where`, `.clip`, `.diff`):** Replaced slow Python `for` loops over `157K` rows with vectorized Pandas/NumPy operations.
- **`groupby` Transformations & Aggregations:** Used `groupby("Country")["Confirmed"].diff()`, `groupby("YearMonth").agg(...)`, and `.transform(lambda s: s.rolling(7).mean())`.
- **Time-Series Indexing & Period Conversion:** Used `pd.to_datetime()`, `dt.year`, `dt.month`, `dt.to_period("M")`, and `rolling(window=7)`.
- **Defensive Error Handling:** Raises actionable `FileNotFoundError` / `ValueError` on missing files or malformed columns and guards division-by-zero in CFR calculations.

---

## 7. Challenges and Solutions

1. **Challenge: Cumulative Data Misinterpretation**  
   *Solution:* Verified that `Confirmed` and `Deaths` are monotonic running totals, computed global totals strictly from `Date.max()`, and derived daily incidence using per-country `.diff()`.
2. **Challenge: Discontinued Recovery Tracking**  
   *Solution:* Discovered during EDA that `Recovered` drops to `0` globally on `2021-08-05` (and for the US on `2020-12-14`). Rather than hiding the column or reporting `0%` recovery, isolated recovery metrics at the `2021-08-04` cutoff and documented the limitation explicitly.
3. **Challenge: Negative Daily Deltas & Single-Day Audit Spikes**  
   *Solution:* Preserved raw diffs for exact reconciliation (`504,153,327`) while clipping negative daily deltas at `0` for trend plots, and added 7-day rolling averages so backlog spikes (Ecuador `2021-07-20`, Chile `2022-03-21`) do not distort long-term trends.
4. **Challenge: Chart Label Collisions & Axis Misrepresentation**  
   *Solution:* Visually inspected every output image; adjusted annotation coordinates in `cases_vs_deaths.png` and `monthly_trend.png` to remove overlap, and capped X-axis ticks at `Apr 2022` in `country_comparison.png` so label padding did not introduce a misleading `Jul 2022` tick.
5. **Challenge: Notebook Relative Path Failures on Windows**  
   *Solution:* Implemented dynamic `PROJECT_ROOT` detection in `covid_analysis.ipynb` and documented `python -m jupyter notebook` for systems where user `Scripts/` is not on `PATH`.

---

## 8. Twenty Technical Interview Questions & Answers

### Q1. Why did you compute global confirmed cases using the latest date instead of `df["Confirmed"].sum()`?
**Answer:** In time-series surveillance datasets like JHU CSSE, `Confirmed` and `Deaths` are **cumulative totals** up to each date. Summing across all 816 days would repeatedly recount the same patient hundreds of times. To get total cumulative cases, we filter to the latest date snapshot (`df[df["Date"] == df["Date"].max()]["Confirmed"].sum()`), which equals `504,153,327` cases across `193` countries.

### Q2. How did you derive daily new cases from cumulative totals, and what bug happens if you skip `groupby("Country")`?
**Answer:** I sorted by `["Country", "Date"]` and used `df.groupby("Country")["Confirmed"].diff().fillna(df["Confirmed"])`. Without `groupby("Country")`, Pandas computes differences across country boundaries—for example, subtracting Afghanistan's final cumulative count from Albania's first-day count, producing huge erroneous negative values!

### Q3. Why did some rows have negative `Daily_Confirmed` or `Daily_Deaths` values, and how did you handle them?
**Answer:** Health ministries occasionally audit and remove previously misclassified cases or duplicates, causing cumulative counts to dip (`101` negative case rows totaling `-663,553` and `140` negative death rows totaling `-5,919`). I kept `Daily_Confirmed_Raw` for exact cumulative reconciliation (`504,153,327`) and clipped `Daily_Confirmed` at `0` for incidence bar/line charts so negative spikes don't imply "negative infections."

### Q4. How did you handle missing values in `dataset/covid_data.csv`?
**Answer:** First, `inspect_raw_data()` checks explicit nulls with `.isna().sum()`, which were `0` across all 5 columns. However, **implicit missingness** existed in `Recovered`: JHU CSSE stopped tracking recoveries globally on `2021-08-05`, setting subsequent values to `0` (`255` dates). In addition to forward-filling cumulative columns if explicit numeric gaps appear in future files, I reported recovery metrics as of the `2021-08-04` tracking cutoff (`130,898,355` recoveries, `65.20%`) and documented the discontinuation.

### Q5. Why did you exclude 5 entities (`Diamond Princess`, `MS Zaandam`, Olympics, `Antarctica`)?
**Answer:** Our goal was a country-level comparison. Those 5 entries represent cruise ships, temporary sporting events, and an uninhabited continent (`4,080` rows, `2,132` combined cases, `15` deaths). Excluding them yields `193` countries/territories while logging their exact counts in the cleaning audit report for full reproducibility.

### Q6. Why did you standardize `"Taiwan*"` to `"Taiwan"`?
**Answer:** In the JHU CSSE feed, Taiwan carries a footnote asterisk (`Taiwan*`). Stripping whitespace and mapping `COUNTRY_NAME_MAP = {"Taiwan*": "Taiwan"}` ensures clean display labels in tables and charts without affecting row integrity.

### Q7. How do you compute Case Fatality Rate (CFR), and how did you prevent `ZeroDivisionError`?
**Answer:** CFR is `(Deaths / Confirmed) * 100`. Instead of Python division or risky element-wise division that produces `inf`/`NaN`, I used vectorized `np.where(df["Confirmed"] > 0, (df["Deaths"] / df["Confirmed"]) * 100.0, 0.0)`. That cleanly handles countries or early dates with `0` confirmed cases (including the single Sudan `2020-03-13` anomaly where `Deaths=1, Confirmed=0`).

### Q8. Why did you filter countries by `>= 100,000` confirmed cases when ranking highest CFR?
**Answer:** Countries with very small case counts or sparse testing create extreme statistical noise—for instance, `Yemen` had `18.18%` CFR with only `11,817` reported cases, and `MS Zaandam` had `22.2%` (`2/9`). Requiring at least `100,000` confirmed cases highlights high-volume countries where CFR differences (`Peru 5.98%`, `Mexico 5.66%` vs `Global 1.23%`) are more informative, while still keeping Yemen visible in the log-log scatter plot.

### Q9. Why does `cases_vs_deaths.png` use log-log axes instead of linear axes?
**Answer:** Country totals span over 7 orders of magnitude—from `1` case in Micronesia to `80.6M` in the US. On a linear scale, ~170 countries would pile tightly into the bottom-left corner near `(0, 0)`. A log-log scale spreads all `190` non-zero-death countries evenly so both small and large nations remain legible relative to constant CFR diagonal lines.

### Q10. Why did you compute both Pearson `r` (linear and `log10`) and Spearman `rho`?
**Answer:** Linear Pearson correlation (`0.9059`) can be heavily influenced by extreme high-magnitude outliers like the US, Brazil, and India. Computing Pearson `r` on `log10`-transformed values (`0.9165`) checks power-law linearity across scales, while Spearman rank correlation (`0.9236`) measures monotonic rank agreement without assuming normality or linearity.

### Q11. Why did you add a 7-day rolling average in `cases_trend.png`?
**Answer:** Daily COVID-19 reporting exhibits strong 7-day seasonality (many laboratories and municipal health departments report lower numbers on Saturday/Sunday and catch up Monday/Tuesday) as well as administrative batch dumps. Using `.rolling(window=7, min_periods=1).mean()` isolates the true epidemiological wave trajectory.

### Q12. Why did global monthly cases peak in `2022-01` (`90.22M`) while deaths peaked in `2021-01` (`417.4K`)?
**Answer:** Multiple real-world factors decoupled infections from mortality: global vaccine rollout during 2021, prior infection-induced immunity, improved clinical treatments (e.g., dexamethasone, antivirals), expanded testing availability, and lower intrinsic severity of the Omicron variant compared to Delta/ancestral strains. Consequently, annual CFR dropped from `2.24%` (2020) to `1.73%` (2021) to `0.35%` (early 2022).

### Q13. Why is `2022-04` lower than `2022-03` in `monthly_trend.png`, and how did you avoid misinterpreting it?
**Answer:** The frozen dataset snapshot ends on `2022-04-16`, so `2022-04` only contains **16 days** (`15.76M` cases) compared to `2022-03`'s full 31 days (`51.39M`), just as `2020-01` only tracks 10 days (`2020-01-22` to `2020-01-31`). My `get_monthly_trends()` function explicitly aggregates `Days_Tracked`, and the chart appends `*` to partial months in the X-axis footnote.

### Q14. What is the difference between `loc` and `iloc` in Pandas, and where did you use them?
**Answer:** `.loc` selects by **label or boolean condition** (inclusive slicing), whereas `.iloc` selects strictly by **0-based integer position**. For example, I used `.loc[neg_cases_mask, "Daily_Confirmed_Raw"]` for conditional label assignment/filtering, and `.iloc[0]` in visualization annotation loops to extract scalar coordinates after filtering a single country row.

### Q15. Why did you avoid iterating over rows (`iterrows()`) in `data_cleaning.py` and `analysis.py`?
**Answer:** `iterrows()` boxes every row into a Python `Series` inside a Python loop, which is orders of magnitude slower on `157K+` rows. Vectorized NumPy/Pandas operations (`groupby().diff()`, `np.where()`, `.clip()`, `.rolling()`) execute in compiled C/Cython loops and run in milliseconds.

### Q16. How did you make imports work both when running `python src/analysis.py` and when importing `from src.analysis import ...`?
**Answer:** Running `python src/analysis.py` puts `src/` on `sys.path[0]`, whereas running from a notebook or `python -m src.analysis` puts the project root on `sys.path`. Using a clean `try: from src.data_cleaning import ... except ImportError: from data_cleaning import ...` fallback handles both execution modes cleanly without requiring brittle `PYTHONPATH` edits on Windows.

### Q17. How did you ensure Windows compatibility for paths and Jupyter execution?
**Answer:** First, I avoided hardcoded forward/back-slash strings and used `pathlib.Path(__file__).resolve().parent.parent` for relative project paths. Second, in `covid_analysis.ipynb`, I auto-detected `PROJECT_ROOT` whether Jupyter started in the root directory or `notebooks/`. Third, I documented `python -m jupyter notebook` in case a Windows user's `Scripts/` directory isn't added to `PATH`.

### Q18. What is the difference between Case Fatality Rate (CFR) and Infection Fatality Rate (IFR)?
**Answer:** **CFR** divides reported deaths by **confirmed (tested)** cases (`Deaths / Confirmed`). **IFR** divides deaths by **all true infections** (including untested/asymptomatic cases estimated via seroprevalence surveys). Because testing rates vary dramatically by country and time period, CFR tends to overestimate true IFR and makes cross-country comparisons sensitive to testing capacity.

### Q19. If the dataset grew from 5 MB to 50 GB, how would you scale this pipeline?
**Answer:** Pure in-memory Pandas would hit RAM bottlenecks. I would switch to **chunked ingestion** (`pd.read_csv(..., chunksize=...)`) or **columnar Parquet partitioning** processed via **Polars**, **DuckDB**, or **PySpark** (partitioned by `Country` so `.diff()` window functions still run in parallel per country without shuffling across partitions), and cache intermediate aggregated tables rather than re-reading raw CSVs for every chart.

### Q20. How would you test this data pipeline automatically in a production engineering setting?
**Answer:** I would add `pytest` unit tests covering: (1) synthetic DataFrames testing edge cases (missing columns raising `ValueError`, duplicate `(Date, Country)` deduplication, `0` confirmed cases avoiding `ZeroDivisionError` in CFR, multi-country boundaries in `diff()`, negative audit clipping); (2) data quality assertions (`assert clean_df.duplicated(["Date", "Country"]).sum() == 0`, `assert (clean_df["Confirmed"] >= 0).all()`); and (3) smoke tests verifying all 6 PNG outputs are generated and non-empty.

---

## 9. Possible Future Improvements

- **Population Normalization:** Merge UN/World Bank country population figures to analyze **Cases per 100K** and **Deaths per Million** instead of raw counts alone.
- **Vaccination & Stringency Correlation:** Join Our World in Data vaccination rates (`people_fully_vaccinated_per_hundred`) to quantify how vaccination coverage impacted wave CFRs across countries.
- **Interactive Dashboard:** Build a Streamlit or Plotly dashboard allowing users to filter date windows, compare any subset of countries, and inspect raw vs. 7-day smoothed metrics interactively.
- **Automated Testing & CI:** Add a `tests/` suite with `pytest` and a GitHub Actions workflow to validate cleaning invariants and chart generation on every push.
