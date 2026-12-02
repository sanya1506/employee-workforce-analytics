"""
01_download_data.py
-------------------
Downloads the IBM HR Analytics Employee Attrition & Performance dataset from Kaggle
(pavansubhasht/ibm-hr-analytics-attrition-dataset) and saves it to
data/ibm_hr_attrition.csv after basic validation and cleaning.

Requires Kaggle API credentials, in either:
  * ~/.kaggle/kaggle.json   (Kaggle -> Settings -> API -> "Create New Token"), or
  * KAGGLE_USERNAME / KAGGLE_KEY environment variables.

Run from the project root:
    python src/01_download_data.py
"""

import shutil
from pathlib import Path

import kagglehub
import pandas as pd

DATASET_HANDLE = "pavansubhasht/ibm-hr-analytics-attrition-dataset"
SOURCE_FILE = "WA_Fn-UseC_-HR-Employee-Attrition.csv"

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
OUTPUT_PATH = DATA_DIR / "ibm_hr_attrition.csv"

EXPECTED_COLUMNS = {
    "Age", "Attrition", "BusinessTravel", "Department", "DistanceFromHome",
    "EnvironmentSatisfaction", "JobInvolvement", "JobLevel", "JobRole",
    "JobSatisfaction", "MaritalStatus", "MonthlyIncome", "NumCompaniesWorked",
    "OverTime", "PercentSalaryHike", "PerformanceRating", "StockOptionLevel",
    "TotalWorkingYears", "TrainingTimesLastYear", "WorkLifeBalance", "YearsAtCompany",
    "YearsInCurrentRole", "YearsSinceLastPromotion", "YearsWithCurrManager",
    "EmployeeNumber",
}
# Constant columns in this dataset carry no information.
CONSTANT_COLUMNS = ["EmployeeCount", "Over18", "StandardHours"]


def main() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    print(f"Downloading Kaggle dataset: {DATASET_HANDLE} ...")
    download_dir = Path(kagglehub.dataset_download(DATASET_HANDLE))

    source = download_dir / SOURCE_FILE
    if not source.exists():
        matches = list(download_dir.rglob("*.csv"))
        if not matches:
            raise FileNotFoundError(f"No CSV found in {download_dir}")
        source = matches[0]

    df = pd.read_csv(source)
    missing = EXPECTED_COLUMNS - set(df.columns)
    if missing:
        raise ValueError(f"Downloaded file is missing expected columns: {sorted(missing)}")

    df = df.drop(columns=[c for c in CONSTANT_COLUMNS if c in df.columns])
    df = df.drop_duplicates(subset="EmployeeNumber")
    df.to_csv(OUTPUT_PATH, index=False)

    # Keep an untouched copy of the original file for auditability.
    shutil.copy2(source, DATA_DIR / SOURCE_FILE)

    print(f"Saved {len(df):,} rows x {df.shape[1]} columns -> "
          f"{OUTPUT_PATH.relative_to(PROJECT_ROOT)}")
    print(f"Missing values: {int(df.isna().sum().sum())}")
    print(f"Attrition: {(df['Attrition'] == 'Yes').mean():.1%} "
          f"({(df['Attrition'] == 'Yes').sum()} of {len(df)} employees left)")
    print("\nHeadcount by department:")
    print(df["Department"].value_counts().to_string())


if __name__ == "__main__":
    main()
