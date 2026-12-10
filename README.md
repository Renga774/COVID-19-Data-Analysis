# COVID-19 Global Data Analysis Using Python

An end-to-end, beginner-friendly exploratory data analysis (EDA) and visualization project examining global COVID-19 trends from **January 22, 2020 to April 16, 2022** using Python, Pandas, NumPy, Matplotlib, Seaborn, and Jupyter Notebook.

---

## Project Overview

The COVID-19 pandemic generated massive daily public health records across nearly 200 countries and territories. However, raw surveillance feeds present practical engineering and analytical challenges: reported metrics are cumulative rather than daily, non-sovereign entities (cruise ships and sporting events) appear alongside countries, national health ministries occasionally issue retrospective downward corrections, and global recovery tracking was discontinued mid-pandemic.

This project implements a clean, modular Python data pipeline (`src/`) alongside an interactive Jupyter Notebook (`notebooks/covid_analysis.ipynb`) to clean, audit, analyze, and visualize real-world pandemic data.

---

## Problem Statement

Given daily country-level COVID-19 cumulative records, how can we reliably clean and analyze the data to understand:
- **Total confirmed cases**, **total deaths**, and **total recoveries** (where available)?
- **Country-wise distribution** and the **top 10 most affected nations**?
- **Daily and monthly case trends**, smoothing out reporting noise?
- **Death rate (Case Fatality Rate, CFR)** across countries and years?
- **Changes over time** across major pandemic waves (2020 initial surge, 2021 Delta wave, 2022 Omicron wave)?

### Why This Analysis Is Useful & Questions It Answers
Public health agencies, policymakers, and analysts use time-series surveillance data to measure outbreak velocity, identify high-burden regions, evaluate healthcare strain via fatality rates, and distinguish genuine epidemiological surges from reporting artifacts. Specifically, this project answers:
1. How many total cases and deaths occurred globally within the tracked window, and what happened to global recovery reporting?
2. Which countries carried the highest absolute case burden versus the highest Case Fatality Rate?
3. When did daily and monthly infections and deaths peak worldwide?
4. How strongly do confirmed case counts correlate with reported deaths across nations?
5. How did fatality rates shift across 2020, 2021, and early 2022?

---

## Objectives

1. Acquire and document a genuine, publicly available country-level COVID-19 dataset.
2. Build a reproducible data-cleaning pipeline that handles types, missing/untracked values, duplicates, non-country records, and cumulative-to-daily transformations.
3. Perform structured Exploratory Data Analysis (EDA) across global, country, yearly, monthly, and daily dimensions.
4. Generate six publication-ready, clearly labeled visualizations saved to `outputs/`.
5. Document verified findings, data limitations, Windows setup instructions, and interview talking points.

---

## Dataset Source and Description

- **File Location:** `dataset/covid_data.csv` (`5,512,931` bytes)
- **Packaged Source:** [`datasets/covid-19`](https://github.com/datasets/covid-19) (`data/countries-aggregated.csv`)
- **Upstream Primary Source:** [Johns Hopkins University Center for Systems Science and Engineering (JHU CSSE) COVID-19 Data Repository](https://github.com/CSSEGISandData/COVID-19)
- **Licenses:**
  - `datasets/covid-19` package & normalization: **Open Data Commons Public Domain Dedication and License (ODC-PDDL)**
  - Upstream JHU CSSE COVID-19 Data: **Creative Commons Attribution 4.0 International (CC BY 4.0)**
- **Coverage:** Frozen historical snapshot covering **816 days** (`2020-01-22` to `2022-04-16`) across **198 raw entities** (`161,568` rows x `5` columns).

### Columns Description

| Column | Raw Type | Cleaned Type | Description |
| :--- | :--- | :--- | :--- |
| `Date` | `object` | `datetime64[ns]` | Observation date (`YYYY-MM-DD`). |
| `Country` | `object` | `object` | Country or territory name (`Taiwan*` standardized to `Taiwan`; 5 non-country entries excluded). |
| `Confirmed` | `int64` | `int64` | Cumulative confirmed COVID-19 cases up to `Date`. |
| `Recovered` | `int64` | `int64` | Cumulative reported recoveries up to `Date` (discontinued globally after `2021-08-04`). |
| `Deaths` | `int64` | `int64` | Cumulative reported COVID-19 deaths up to `Date`. |

### Manual Download Instructions (If Re-Downloading)
If you ever need to download `dataset/covid_data.csv` manually on Windows:
1. **Via Browser:** Visit `https://raw.githubusercontent.com/datasets/covid-19/main/data/countries-aggregated.csv` and save the file as `dataset/covid_data.csv`.
2. **Via Windows PowerShell:**
   ```powershell
   New-Item -ItemType Directory -Force -Path dataset | Out-Null
   Invoke-WebRequest -Uri "https://raw.githubusercontent.com/datasets/covid-19/main/data/countries-aggregated.csv" -OutFile "dataset\covid_data.csv"
   ```

---

## Technologies Used

- **Python 3** (verified on Python `3.13.5`)
- **Pandas** (`>=2.0.0`) — data loading, cleaning, grouped time-series differencing, aggregations
- **NumPy** (`>=1.26.0`) — vectorized conditional arithmetic and log transformations
- **Matplotlib** (`>=3.8.0`) — custom formatting, dual-panel subplots, annotations, high-DPI exports
- **Seaborn** (`>=0.13.0`) — visual styling, palettes, bar charts
- **Jupyter Notebook / nbconvert** (`>=1.0.0`) — interactive reproducible analysis notebook

---

## Project Folder Structure

```text
COVID-19-Data-Analysis/
├── dataset/
│   └── covid_data.csv             # Raw JHU CSSE aggregated dataset (161,568 rows)
├── notebooks/
│   └── covid_analysis.ipynb       # Interactive executed walkthrough notebook
├── outputs/
│   ├── cases_trend.png            # Daily confirmed cases & 7-day rolling average
│   ├── top_10_countries.png       # Top 10 countries by confirmed cases
│   ├── death_analysis.png         # Top 10 countries by deaths & Case Fatality Rate
│   ├── monthly_trend.png          # Monthly new confirmed cases & deaths waves
│   ├── cases_vs_deaths.png        # Confirmed cases vs. deaths scatter (log-log)
│   └── country_comparison.png     # Cumulative trajectories of top 6 countries
├── src/
│   ├── data_cleaning.py           # Loading, inspection, cleaning, daily diffs
│   ├── analysis.py                # Global KPIs, rankings, daily/monthly/yearly EDA
│   └── visualization.py           # Chart generation saved to outputs/
├── INTERVIEW_PREPARATION.md       # 2-min pitch + 20 Q&A + workflow guide
├── README.md                      # Project documentation
├── requirements.txt               # Python library dependencies
└── .gitignore                     # Ignored cache, venv, and temporary files
```

---

## Installation Instructions (Windows)

1. **Clone or open the repository** in PowerShell or Command Prompt:
   ```powershell
   cd path\to\COVID-19-Data-Analysis
   ```

2. **Create and activate a virtual environment (recommended):**
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```
   *(If PowerShell blocks script execution, run `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` once, or use Command Prompt: `.venv\Scripts\activate.bat`.)*

3. **Install required libraries:**
   ```powershell
   pip install -r requirements.txt
   ```

---

## How to Run the Project

### Option 1: Run the Modular Python Scripts
Run each stage directly from the project root (`COVID-19-Data-Analysis/`):

```powershell
# 1. Run data inspection and cleaning summary
python src/data_cleaning.py

# 2. Run full Exploratory Data Analysis (prints cleaning audit + all EDA tables)
python src/analysis.py

# 3. Generate all 6 charts into outputs/
python src/visualization.py
```

### Option 2: Run the Jupyter Notebook
Launch Jupyter Notebook using `python -m jupyter notebook` (works on Windows even if Python's `Scripts\` folder is not in `PATH`):

```powershell
python -m jupyter notebook notebooks/covid_analysis.ipynb
```

Or execute the notebook headlessly from the command line:

```powershell
python -m nbconvert --to notebook --execute --inplace notebooks/covid_analysis.ipynb
```

---

## Data Cleaning Methodology

All cleaning logic is implemented in [`src/data_cleaning.py`](src/data_cleaning.py):
1. **Schema & Initial Inspection (`load_raw_data`, `inspect_raw_data`):** Validates required columns (`Date`, `Country`, `Confirmed`, `Recovered`, `Deaths`), displays the first 5 rows, checks shape (`161,568 x 5`), missing values (`0` explicit nulls), and duplicate `(Date, Country)` keys (`0` duplicates).
2. **Country Standardization & Non-Country Filtering:** Strips whitespace, renames `Taiwan*` to `Taiwan`, and filters `5` non-country entities (`Antarctica`, `Diamond Princess`, `MS Zaandam`, `Summer Olympics 2020`, `Winter Olympics 2022` — `4,080` rows accounting for `2,132` combined cases and `15` deaths) while recording their exact totals in the cleaning audit log. This leaves **193 countries and territories** (`157,488` rows).
3. **Type Conversion & Deduplication:** Parses `Date` into `datetime64[ns]`, enforces non-negative `int64` types on numeric columns (with per-country forward-fill support if gaps occur in future feeds), and removes any duplicate `(Date, Country)` rows.
4. **Logical Anomaly Checks:** Detects `1` row where `Deaths > Confirmed` (`Sudan` on `2020-03-13`: `Confirmed=0, Deaths=1`) and `25` rows where `Recovered > Confirmed` (reporting-lag artifacts in `Liechtenstein`, `Mongolia`, `Seychelles`).
5. **Recovery Tracking Discontinuation Audit:** Identifies `2021-08-04` as the last date with non-zero global recoveries (`255` subsequent dates through `2022-04-16` read `0` globally because JHU CSSE discontinued recovery tracking).
6. **Daily Incidence & Calendar Features:** Sorts chronologically by `["Country", "Date"]`, computes daily changes via `groupby("Country").diff()`, logs negative retrospective audit revisions (`101` case rows totaling `-663,553`; `140` death rows totaling `-5,919`), clips `Daily_Confirmed` and `Daily_Deaths` at `0` for trend plotting, and extracts `Year`, `Month`, and `YearMonth`.

---

## Exploratory Data Analysis (EDA) Methodology

Implemented in [`src/analysis.py`](src/analysis.py):
- **Global Snapshot Metrics (`compute_global_summary`):** Computes cumulative global totals strictly from the latest date (`2022-04-16`) to avoid double-counting running totals, and evaluates tracked recoveries separately at the `2021-08-04` reporting cutoff.
- **Country Rankings & Case Fatality Rate (`get_country_summary`, `get_top_countries`):** Calculates each country's `Death_Rate_Pct` (`Deaths / Confirmed * 100` guarded against zero division), share of global cases/deaths, and ranks top 10 countries by cases, deaths, and CFR (filtered to countries with `>= 100,000` confirmed cases to reduce small-denominator noise).
- **Daily, Monthly, and Yearly Trends (`get_daily_trends`, `get_monthly_trends`):** Aggregates daily global incidence with **7-day rolling averages** (`Cases_7d_Avg`, `Deaths_7d_Avg`) to smooth weekend reporting lags, calculates monthly totals alongside `Days_Tracked` to flag partial boundary months (`2020-01` and `2022-04`), and compares annual CFR trends.
- **Correlation Analysis (`run_full_eda`):** Evaluates Pearson linear, Pearson `log10`, and Spearman rank correlations between country-level confirmed cases and deaths.

---

## Visualizations

### 1. Daily COVID-19 Cases Line Chart
![Daily COVID-19 Confirmed Cases Trend](outputs/cases_trend.png)

### 2. Top 10 Countries by Confirmed Cases
![Top 10 Countries by Confirmed Cases](outputs/top_10_countries.png)

### 3. Deaths Comparison & Case Fatality Rate
![Deaths and CFR Comparison](outputs/death_analysis.png)

### 4. Monthly Pandemic Wave Trends
![Monthly COVID-19 Cases and Deaths](outputs/monthly_trend.png)

### 5. Confirmed Cases vs. Deaths (Log-Log Scatter)
![Confirmed Cases vs Deaths](outputs/cases_vs_deaths.png)

### 6. Country-Wise Cumulative Trajectory Comparison
![Top 6 Countries Trajectory Comparison](outputs/country_comparison.png)

---

## Actual Findings

All metrics below are generated directly from executing `src/analysis.py` on `dataset/covid_data.csv`:

- **Global Totals (`2020-01-22` to `2022-04-16` across 193 countries/territories):**
  - **Total Confirmed Cases:** `504,153,327`
  - **Total Reported Deaths:** `6,197,144`
  - **Global Case Fatality Rate (CFR):** `1.23%`
  - **Tracked Recoveries (as of `2021-08-04` cutoff):** `130,898,355` (`65.20%` of `200,756,997` cases at that date)
- **Geographic Concentration:**
  - The top 3 countries—**US** (`80,625,120`, `15.99%`), **India** (`43,042,097`, `8.54%`), and **Brazil** (`30,250,077`, `6.00%`)—account for **30.53%** of all global confirmed cases.
  - The top 3 countries by absolute deaths are **US** (`988,609`, `1.23%` CFR), **Brazil** (`662,185`, `2.19%` CFR), and **India** (`521,751`, `1.21%` CFR).
  - Among countries with at least `100,000` confirmed cases, the highest CFRs appear in **Peru** (`5.98%`), **Mexico** (`5.66%`), and **Egypt** (`4.79%`), whereas **South Korea** maintained a notably low `0.13%` CFR despite `16.31M` cases.
- **Pandemic Wave Peaks & Decoupling of Cases vs. Deaths:**
  - **Cases peaked during Omicron:** Single-day global cases peaked at `4,089,026` on **2022-01-19**, the 7-day rolling average peaked at `3,436,979.57` on **2022-01-24**, and **January 2022** recorded the highest monthly surge (`90,223,548` cases).
  - **Deaths peaked a year earlier:** Monthly global deaths peaked in **January 2021** (`417,440` deaths), and the 7-day rolling death average peaked at `14,783.29` on **2021-01-26** (while the single-day maximum of `20,726` on `2021-07-20` reflects an `8,786`-death backlog audit in Ecuador).
  - **Declining Annual CFR:** Annual incremental CFR declined steadily from **2.24%** in `2020` (`83.87M` cases, `1.88M` deaths) to **1.73%** in `2021` (`205.45M` cases, `3.56M` deaths) and **0.35%** in `2022` through April 16 (`215.50M` cases, `761.95K` deaths).
- **Case-to-Death Correlation:**
  - Across the `190` countries with non-zero deaths (3 territories—`Holy See`, `Marshall Islands`, and `Micronesia`—reported `0` deaths), confirmed cases and deaths exhibit strong positive correlation: `Pearson r = 0.9059` (linear), `0.9165` (`log10`), and `Spearman rho = 0.9236`.

---

## Limitations

- **Frozen Snapshot Window:** The source dataset ends on **2022-04-16** and excludes later 2022–2023 waves because upstream JHU CSSE collection ceased in 2023.
- **Incomplete Recovery Data:** Individual countries (e.g., US after `2020-12-13`) and global tracking overall (after `2021-08-04`) stopped reporting recoveries, leaving `Recovered = 0` for the final 255 days.
- **Testing & Ascertainment Bias:** Confirmed case counts reflect testing availability rather than true infection incidence; under-testing inflates CFR in lower-testing regions.
- **Backlog Audits & Reporting Lags:** Multi-week or multi-month death/case reconciliations appear as sudden single-day spikes (e.g., Ecuador `2021-07-20`, Chile `2022-03-21`) or negative daily adjustments (`663,553` negative case adjustments clipped in trend charts).
- **No Population Normalization:** Country rankings reflect total counts rather than per-capita rates (cases/deaths per 100,000 residents).

---

## Future Improvements

- Merge World Bank / UN population estimates to compute **cases per 100K** and **deaths per million**.
- Integrate Our World in Data vaccination coverage metrics to quantify vaccine impact on wave fatality rates.
- Build an interactive **Streamlit** or **Plotly** dashboard for custom country and date-range exploration.
- Add automated **`pytest`** unit and data-quality tests with GitHub Actions CI.
