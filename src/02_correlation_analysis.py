"""
02_correlation_analysis.py
--------------------------
Historical ("past") driver analysis on the IBM HR attrition data:

  1. Point-biserial correlation of every numeric / encoded feature with Attrition
  2. Correlation matrix among the strongest drivers (collinearity check)
  3. Cramér's V association for categorical features (JobRole, OverTime, ...)
  4. Department-level logistic regressions: which drivers matter in each department
  5. Hypothesis tests: chi-square (categorical) and Mann-Whitney U (numeric)

Engineered domain features (see workforce.engineer_rowwise): TenureRatio,
RoleStagnation, PromotionGap, SatisfactionIndex.

Outputs (data/):
  attrition_correlations.csv, driver_correlation_matrix.csv,
  categorical_associations.csv, department_drivers.csv, statistical_tests.csv

Run from the project root (after 01_download_data.py):
    python src/02_correlation_analysis.py
"""

import numpy as np
import pandas as pd

import workforce as wf


def run_statistical_tests(df: pd.DataFrame) -> pd.DataFrame:
    """Run chi-square and Mann-Whitney U tests vs. Attrition, print and return them."""
    tests = wf.statistical_tests(df)
    print("\n" + "=" * 72)
    print(f"5. HYPOTHESIS TESTS vs ATTRITION (alpha = {wf.ALPHA})")
    print("=" * 72)
    for test_name, g in tests.groupby("Test", sort=False):
        print(f"\n{test_name}:")
        for r in g.itertuples():
            verdict = "SIGNIFICANT" if r.Significant else "not significant"
            print(f"   {r.Feature:<18} p = {r.p_value:.2e}  [{verdict}]  {r.Finding}")
    return tests


def main() -> None:
    if not wf.RAW_PATH.exists():
        raise FileNotFoundError(f"{wf.RAW_PATH} not found. Run `python src/01_download_data.py` first.")

    df = wf.prepare(pd.read_csv(wf.RAW_PATH))
    pd.set_option("display.width", 140)

    # ---- 1. Correlation with attrition ------------------------------------ #
    corr = wf.attrition_correlations(df)
    corr.to_csv(wf.CORRELATIONS_PATH, index=False)
    print("=" * 72)
    print("1. CORRELATION WITH ATTRITION (point-biserial r, sorted by |r|)")
    print("=" * 72)
    print(corr[["Label", "r", "p_value", "Significant"]].to_string(
        index=False, float_format=lambda v: f"{v:.4f}"))

    # ---- 2. Correlation matrix among the top drivers ---------------------- #
    top = corr.head(12)["Feature"].tolist()
    matrix = df[top + ["AttritionFlag"]].corr().rename(
        index=lambda c: wf.FEATURE_LABELS.get(c, c) if c != "AttritionFlag" else "Attrition",
        columns=lambda c: wf.FEATURE_LABELS.get(c, c) if c != "AttritionFlag" else "Attrition",
    )
    matrix.round(3).to_csv(wf.CORR_MATRIX_PATH)
    # Upper triangle only (each pair once, no diagonal), then keep |r| > 0.6.
    drivers_only = matrix.drop(index="Attrition", columns="Attrition")
    upper = drivers_only.where(np.triu(np.ones(drivers_only.shape, dtype=bool), k=1))
    strong_pairs = upper.stack().dropna().reset_index()
    strong_pairs.columns = ["Feature A", "Feature B", "r"]
    strong_pairs = strong_pairs[strong_pairs["r"].abs() > 0.6].sort_values(
        "r", key=abs, ascending=False)
    print("\n2. COLLINEAR DRIVER PAIRS (|r| > 0.6) - avoid using both in one regression:")
    print(strong_pairs.round(3).to_string(index=False) if not strong_pairs.empty else "   none")

    # ---- 3. Categorical associations -------------------------------------- #
    cat = wf.cramers_v_table(df)
    cat.to_csv(wf.CATEGORICAL_ASSOC_PATH, index=False)
    print("\n" + "=" * 72)
    print("3. CATEGORICAL ASSOCIATION WITH ATTRITION (Cramer's V)")
    print("=" * 72)
    print(cat.to_string(index=False, float_format=lambda v: f"{v:.4f}"))

    # ---- 4. Department-level regression ----------------------------------- #
    drivers = wf.department_regression(df)
    drivers.to_csv(wf.DEPT_DRIVERS_PATH, index=False)
    print("\n" + "=" * 72)
    print("4. DEPARTMENT INSIGHTS (logistic regression, odds ratio per +1 SD)")
    print("=" * 72)
    for dept, g in drivers.groupby("Department", sort=False):
        sub = df if dept == "All Departments" else df[df["Department"] == dept]
        print(f"\n{dept}: headcount {len(sub)}, attrition {wf.attrition_rate(sub):.1f}%, "
              f"overtime ratio {wf.overtime_ratio(sub):.1f}%  "
              f"[reliability: {g['Reliability'].iloc[0]}]")
        g = g.sort_values("Coefficient", ascending=False)
        risk = g.head(3)
        protect = g.tail(3).iloc[::-1]
        print("   Top risk drivers      : " + "; ".join(
            f"{r.Label} (OR {r.OddsRatio:.2f})" for r in risk.itertuples()))
        print("   Top protective factors: " + "; ".join(
            f"{r.Label} (OR {r.OddsRatio:.2f})" for r in protect.itertuples()))

    # ---- 5. Hypothesis tests ---------------------------------------------- #
    tests = run_statistical_tests(df)
    tests.to_csv(wf.STAT_TESTS_PATH, index=False)

    print(f"\nSaved outputs to {wf.DATA_DIR.relative_to(wf.PROJECT_ROOT)}/")


if __name__ == "__main__":
    main()
