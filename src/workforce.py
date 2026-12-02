"""
workforce.py
------------
Shared configuration, feature engineering, KPI definitions and statistical helpers
used by the pipeline scripts (02_*, 03_*) and the Streamlit dashboard (app.py).

Dataset: IBM HR Analytics Employee Attrition & Performance (Kaggle:
pavansubhasht/ibm-hr-analytics-attrition-dataset), 1,470 employees, one snapshot.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency, mannwhitneyu, pointbiserialr
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

# --------------------------------------------------------------------------- #
# Paths
# --------------------------------------------------------------------------- #
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
RAW_PATH = DATA_DIR / "ibm_hr_attrition.csv"
SCORED_PATH = DATA_DIR / "scored_employees.csv"
METRICS_PATH = DATA_DIR / "model_metrics.json"
CORRELATIONS_PATH = DATA_DIR / "attrition_correlations.csv"
CORR_MATRIX_PATH = DATA_DIR / "driver_correlation_matrix.csv"
CATEGORICAL_ASSOC_PATH = DATA_DIR / "categorical_associations.csv"
DEPT_DRIVERS_PATH = DATA_DIR / "department_drivers.csv"
STAT_TESTS_PATH = DATA_DIR / "statistical_tests.csv"
FAIRNESS_PATH = DATA_DIR / "fairness_audit.csv"
MODEL_DIR = PROJECT_ROOT / "models"
MODEL_PATH = MODEL_DIR / "attrition_model.pkl"

SEED = 42

# --------------------------------------------------------------------------- #
# Risk tiers (on the class-balanced model score)
# --------------------------------------------------------------------------- #
LOW_MAX = 0.40    # Low    : p < 0.40
HIGH_MIN = 0.70   # Medium : 0.40 <= p <= 0.70 ; High : p > 0.70
RISK_ORDER = ["Low", "Medium", "High"]

TRAVEL_LEVELS = {"Non-Travel": 0, "Travel_Rarely": 1, "Travel_Frequently": 2}
SATISFACTION_COLUMNS = ["JobSatisfaction", "EnvironmentSatisfaction",
                        "RelationshipSatisfaction", "WorkLifeBalance"]

# Hypothesis-test configuration.
CHI_SQUARE_COLUMNS = ["OverTime", "Department", "JobRole", "MaritalStatus", "BusinessTravel"]
MANN_WHITNEY_COLUMNS = ["MonthlyIncome", "Age", "DistanceFromHome", "YearsAtCompany"]
ALPHA = 0.05

# --------------------------------------------------------------------------- #
# Feature sets
# --------------------------------------------------------------------------- #
# Every numeric / binary-encoded column screened in the correlation analysis.
CORRELATION_FEATURES = [
    "Age", "DailyRate", "DistanceFromHome", "Education", "EnvironmentSatisfaction",
    "HourlyRate", "JobInvolvement", "JobLevel", "JobSatisfaction", "MonthlyIncome",
    "MonthlyRate", "NumCompaniesWorked", "PercentSalaryHike", "PerformanceRating",
    "RelationshipSatisfaction", "StockOptionLevel", "TotalWorkingYears",
    "TrainingTimesLastYear", "WorkLifeBalance", "YearsAtCompany", "YearsInCurrentRole",
    "YearsSinceLastPromotion", "YearsWithCurrManager",
    # engineered / encoded
    "OverTimeFlag", "BusinessTravelLevel", "IsSingle", "IsMale", "RelativePay",
    "TenureRatio", "RoleStagnation", "PromotionGap", "SatisfactionIndex", "JobHopRate",
]

# Categorical columns screened with Cramér's V.
CATEGORICAL_FEATURES_ASSOC = [
    "OverTime", "JobRole", "MaritalStatus", "BusinessTravel", "EducationField",
    "Department", "Gender",
]

# Compact, low-collinearity driver set used for regression (department models and
# the predictive model). Near-duplicates were removed: JobLevel and TotalWorkingYears
# (r > 0.75 with MonthlyIncome), YearsInCurrentRole / YearsWithCurrManager
# (r > 0.75 with YearsAtCompany).
DRIVER_FEATURES = [
    "OverTimeFlag", "MonthlyIncome", "Age", "YearsAtCompany", "YearsSinceLastPromotion",
    "JobSatisfaction", "EnvironmentSatisfaction", "WorkLifeBalance", "JobInvolvement",
    "RelationshipSatisfaction", "StockOptionLevel", "DistanceFromHome",
    "NumCompaniesWorked", "TrainingTimesLastYear", "BusinessTravelLevel", "IsSingle",
]

# Protected / sensitive attributes. They stay in the DESCRIPTIVE analysis (correlations,
# hypothesis tests, department regression, fairness audit) but are excluded from
# the risk score and personas, because the score drives decisions about pay,
# promotion and equity, where age, sex and marital status must not be factors.
PROTECTED_FEATURES = ["Age", "IsSingle", "IsMale"]
FAIRNESS_GROUPS = {"Gender": "Gender", "Age Band": "AgeBand", "Marital Status": "MaritalStatus"}
FOUR_FIFTHS = 0.80  # adverse-impact rule of thumb for selection-rate ratios

# Features that accumulate with age (counts over a career). In the model they acted
# as age proxies (a 45-year-old with 4 prior employers looked like a job-hopper) and
# over-scored employees aged 40-49. They are replaced by career-length-normalised
# rates: JobHopRate (employers per career year) and PromotionGap (already a share of
# tenure). This also raised CV ROC-AUC slightly (0.816 -> 0.819).
AGE_ACCUMULATING_FEATURES = ["NumCompaniesWorked", "YearsSinceLastPromotion"]

# Predictive model inputs: non-protected, non-age-accumulating drivers plus the
# engineered ratios. SatisfactionIndex is excluded because it is the mean of four survey
# items already in the model.
MODEL_NUMERIC_FEATURES = [
    f for f in DRIVER_FEATURES
    if f not in PROTECTED_FEATURES and f not in AGE_ACCUMULATING_FEATURES
] + ["TenureRatio", "RoleStagnation", "PromotionGap", "JobHopRate"]

# Calibration tolerance for the fairness audit: a group's mean predicted probability
# divided by its real attrition rate should sit inside this band.
CALIBRATION_BAND = (0.80, 1.25)
TPR_GAP_LIMIT = 0.10  # max shortfall in share of leavers caught vs the best group
MIN_LEAVERS = 30      # below this, a group's TPR is too noisy to act on alone
MODEL_CATEGORICAL_FEATURES = ["Department"]

# Features used to cluster high-risk employees into personas (K-Means). No protected
# attributes, so personas describe actionable situations rather than who people are.
PERSONA_FEATURES = [
    "MonthlyIncome", "YearsAtCompany", "OverTimeFlag", "SatisfactionIndex",
    "PromotionGap", "BusinessTravelLevel", "StockOptionLevel", "DistanceFromHome",
    "JobHopRate",
]

# Words used to auto-name personas from cluster centroids: (above avg, below avg).
PERSONA_WORDS = {
    "MonthlyIncome": ("Higher earners", "Low earners"),
    "Age": ("Older", "Young"),
    "YearsAtCompany": ("Long-tenured", "New joiners"),
    "OverTimeFlag": ("Overtime-heavy", "No overtime"),
    "SatisfactionIndex": ("Satisfied", "Disengaged"),
    "PromotionGap": ("Promotion-starved", "Recently promoted"),
    "BusinessTravelLevel": ("Frequent travellers", "Non-travellers"),
    "StockOptionLevel": ("Equity holders", "No equity"),
    "DistanceFromHome": ("Long commuters", "Short commuters"),
    "IsSingle": ("Single", "Married / divorced"),
    "JobHopRate": ("Job-hoppers", "Stable careers"),
}

FEATURE_LABELS = {
    "Age": "Age",
    "DailyRate": "Daily Rate",
    "DistanceFromHome": "Distance From Home",
    "Education": "Education Level",
    "EnvironmentSatisfaction": "Environment Satisfaction",
    "HourlyRate": "Hourly Rate",
    "JobInvolvement": "Job Involvement",
    "JobLevel": "Job Level",
    "JobSatisfaction": "Job Satisfaction",
    "MonthlyIncome": "Monthly Income",
    "MonthlyRate": "Monthly Rate",
    "NumCompaniesWorked": "Prior Employers",
    "PercentSalaryHike": "Salary Hike %",
    "PerformanceRating": "Performance Rating",
    "RelationshipSatisfaction": "Relationship Satisfaction",
    "StockOptionLevel": "Stock Option Level",
    "TotalWorkingYears": "Total Working Years",
    "TrainingTimesLastYear": "Trainings Last Year",
    "WorkLifeBalance": "Work-Life Balance",
    "YearsAtCompany": "Years at Company",
    "YearsInCurrentRole": "Years in Current Role",
    "YearsSinceLastPromotion": "Years Since Promotion",
    "JobHopRate": "Job-Hop Rate",
    "YearsWithCurrManager": "Years with Manager",
    "OverTimeFlag": "Works Overtime",
    "BusinessTravelLevel": "Business Travel",
    "IsSingle": "Single",
    "IsMale": "Male",
    "RelativePay": "Pay vs Job-Level Median",
    "TenureRatio": "Tenure Ratio",
    "RoleStagnation": "Role Stagnation",
    "PromotionGap": "Promotion Gap",
    "SatisfactionIndex": "Satisfaction Index",
    "Attrition": "Attrition",
}

# Per-employee driver wording: (label when value is HIGH, label when value is LOW).
DRIVER_LABELS = {
    "OverTimeFlag": ("Works overtime", "No overtime"),
    "MonthlyIncome": ("High income", "Low income"),
    "Age": ("Older employee", "Younger employee"),
    "YearsAtCompany": ("Long tenure", "Short tenure"),
    "YearsSinceLastPromotion": ("Promotion stagnation", "Recently promoted"),
    "JobSatisfaction": ("High job satisfaction", "Low job satisfaction"),
    "EnvironmentSatisfaction": ("High environment satisfaction",
                                "Low environment satisfaction"),
    "WorkLifeBalance": ("Good work-life balance", "Poor work-life balance"),
    "JobInvolvement": ("High job involvement", "Low job involvement"),
    "RelationshipSatisfaction": ("High relationship satisfaction",
                                 "Low relationship satisfaction"),
    "StockOptionLevel": ("Holds stock options", "No stock options"),
    "DistanceFromHome": ("Long commute", "Short commute"),
    "NumCompaniesWorked": ("Job-hopping history", "Few prior employers"),
    "JobHopRate": ("Frequent job changes", "Stable career history"),
    "TrainingTimesLastYear": ("Frequent training", "Little training"),
    "BusinessTravelLevel": ("Frequent business travel", "Little business travel"),
    "IsSingle": ("Single", "Married / divorced"),
    "TenureRatio": ("Most of career here", "New relative to career"),
    "RoleStagnation": ("Stuck in current role", "Not yet settled in role"),
    "PromotionGap": ("Long promotion gap", "Recent promotion"),
    "SatisfactionIndex": ("High overall satisfaction", "Low overall satisfaction"),
}


# --------------------------------------------------------------------------- #
# Feature engineering
# --------------------------------------------------------------------------- #
def engineer_rowwise(df: pd.DataFrame) -> pd.DataFrame:
    """
    Encoded flags and domain features that depend only on each employee's own row.
    Kept separate from `prepare` so the what-if simulator can re-derive features for
    a single modified employee exactly as training did.
    """
    out = df.copy()
    out["OverTimeFlag"] = (out["OverTime"] == "Yes").astype(int)
    out["BusinessTravelLevel"] = out["BusinessTravel"].map(TRAVEL_LEVELS).fillna(1).astype(int)
    out["IsSingle"] = (out["MaritalStatus"] == "Single").astype(int)
    out["IsMale"] = (out["Gender"] == "Male").astype(int)
    # Share of the career spent at this company (loyalty vs. job-hopping profile).
    out["TenureRatio"] = out["YearsAtCompany"] / (out["TotalWorkingYears"] + 1)
    # Share of company tenure spent in the current role (lack of internal mobility).
    out["RoleStagnation"] = out["YearsInCurrentRole"] / (out["YearsAtCompany"] + 1)
    # Share of company tenure spent waiting since the last promotion.
    out["PromotionGap"] = out["YearsSinceLastPromotion"] / (out["YearsAtCompany"] + 1)
    # Employers per career year: job-hopping independent of how long someone has worked.
    out["JobHopRate"] = out["NumCompaniesWorked"] / (out["TotalWorkingYears"] + 1)
    # Overall engagement: mean of the four 1-4 satisfaction / balance surveys.
    out["SatisfactionIndex"] = out[SATISFACTION_COLUMNS].mean(axis=1)
    return out


def prepare(df: pd.DataFrame) -> pd.DataFrame:
    """Add encoded flags, domain features and population-level KPIs to the raw dataset."""
    out = engineer_rowwise(df)
    out["AttritionFlag"] = (out["Attrition"] == "Yes").astype(int)
    out["Status"] = np.where(out["AttritionFlag"] == 1, "Left", "Active")
    # Pay fairness: income relative to the median of the same job level (1.0 = median).
    level_median = out.groupby("JobLevel")["MonthlyIncome"].transform("median")
    out["RelativePay"] = (out["MonthlyIncome"] / level_median).round(3)
    out["AgeBand"] = pd.cut(
        out["Age"], bins=[0, 29, 39, 49, 120], labels=["<30", "30-39", "40-49", "50+"],
    ).astype(str)
    out["TenureBand"] = pd.cut(
        out["YearsAtCompany"], bins=[-1, 2, 5, 10, 100],
        labels=["0-2 yrs", "3-5 yrs", "6-10 yrs", "10+ yrs"],
    ).astype(str)
    return out


# --------------------------------------------------------------------------- #
# KPI definitions
# --------------------------------------------------------------------------- #
def attrition_rate(df: pd.DataFrame) -> float:
    """Attrition Rate = (Employees Left / Total Employees) * 100"""
    return df["AttritionFlag"].sum() / len(df) * 100 if len(df) else 0.0


def overtime_ratio(df: pd.DataFrame) -> float:
    """
    Overtime Ratio (%). The spec defines it as Overtime Hours / Total Working Hours;
    the IBM dataset records overtime only as Yes/No, so the ratio is computed as
    employees working overtime / total employees * 100.
    """
    return df["OverTimeFlag"].mean() * 100 if len(df) else 0.0


def assign_risk_tier(prob: pd.Series) -> pd.Series:
    """Map model score to Low / Medium / High tiers."""
    return pd.Series(
        np.select([prob < LOW_MAX, prob > HIGH_MIN], ["Low", "High"], default="Medium"),
        index=prob.index,
    )


def prior_correct(prob_balanced: np.ndarray, base_rate: float) -> np.ndarray:
    """
    Convert class-balanced logistic scores into calibrated probabilities.
    class_weight='balanced' trains as if the attrition prior were 50%; shifting the
    log-odds by logit(base_rate) restores the true prior, so the probabilities can be
    summed into an expected number of leavers.
    """
    p = np.clip(prob_balanced, 1e-6, 1 - 1e-6)
    logit = np.log(p / (1 - p)) + np.log(base_rate / (1 - base_rate))
    return 1 / (1 + np.exp(-logit))


# --------------------------------------------------------------------------- #
# Statistical helpers
# --------------------------------------------------------------------------- #
def attrition_correlations(df: pd.DataFrame, features=CORRELATION_FEATURES) -> pd.DataFrame:
    """Point-biserial correlation (= Pearson r vs a 0/1 target) of each feature with attrition."""
    rows = []
    y = df["AttritionFlag"]
    if y.nunique() < 2:
        return pd.DataFrame(columns=["Feature", "Label", "r", "p_value", "Significant"])
    for feat in features:
        x = df[feat]
        if x.nunique() < 2:
            continue
        r, p = pointbiserialr(y, x)
        rows.append({"Feature": feat, "Label": FEATURE_LABELS.get(feat, feat),
                     "r": r, "p_value": p, "Significant": p < 0.05})
    out = pd.DataFrame(rows)
    return out.reindex(out["r"].abs().sort_values(ascending=False).index).reset_index(drop=True)


def cramers_v_table(df: pd.DataFrame, columns=CATEGORICAL_FEATURES_ASSOC) -> pd.DataFrame:
    """Cramér's V (0-1 association strength) between each categorical column and attrition."""
    rows = []
    for col in columns:
        table = pd.crosstab(df[col], df["AttritionFlag"])
        if table.shape[0] < 2 or table.shape[1] < 2:
            continue
        chi2, p, _, _ = chi2_contingency(table)
        n = table.to_numpy().sum()
        v = np.sqrt(chi2 / (n * (min(table.shape) - 1)))
        rates = df.groupby(col)["AttritionFlag"].mean() * 100
        rows.append({
            "Feature": col,
            "CramersV": v,
            "p_value": p,
            "Significant": p < 0.05,
            "HighestRiskGroup": rates.idxmax(),
            "HighestGroupAttritionPct": rates.max(),
        })
    return pd.DataFrame(rows).sort_values("CramersV", ascending=False).reset_index(drop=True)


def statistical_tests(df: pd.DataFrame) -> pd.DataFrame:
    """
    Hypothesis tests of attrition vs. candidate drivers ("go beyond what"):
      * Chi-square test of independence for categorical columns
      * Mann-Whitney U (two-sided, non-parametric) comparing leavers vs. stayers
        for skewed numeric columns
    Returns one row per test with p-value, effect description and significance flag.
    """
    rows = []
    left = df[df["Attrition"] == "Yes"]
    stayed = df[df["Attrition"] == "No"]

    for col in CHI_SQUARE_COLUMNS:
        table = pd.crosstab(df[col], df["Attrition"])
        if table.shape[0] < 2 or table.shape[1] < 2:
            continue
        chi2, p, dof, _ = chi2_contingency(table)
        rates = (df.groupby(col)["AttritionFlag"].mean() * 100).sort_values()
        rows.append({
            "Test": "Chi-square",
            "Feature": col,
            "Statistic": chi2,
            "p_value": p,
            "Significant": p < ALPHA,
            "Finding": f"Attrition ranges {rates.iloc[0]:.1f}% ({rates.index[0]}) to "
                       f"{rates.iloc[-1]:.1f}% ({rates.index[-1]})",
        })

    for col in MANN_WHITNEY_COLUMNS:
        if len(left) < 2 or len(stayed) < 2:
            continue
        stat, p = mannwhitneyu(left[col], stayed[col], alternative="two-sided")
        med_l, med_s = left[col].median(), stayed[col].median()
        fmt = (lambda v: f"${v:,.0f}") if col == "MonthlyIncome" else (lambda v: f"{v:,.1f}")
        rows.append({
            "Test": "Mann-Whitney U",
            "Feature": col,
            "Statistic": stat,
            "p_value": p,
            "Significant": p < ALPHA,
            "Finding": f"Median {fmt(med_l)} for leavers vs {fmt(med_s)} for stayers",
        })
    return pd.DataFrame(rows)


def department_regression(df: pd.DataFrame, features=DRIVER_FEATURES) -> pd.DataFrame:
    """
    Fit one standardized, class-balanced logistic regression per department (plus an
    'All Departments' reference). Coefficients are log-odds per +1 standard deviation,
    so drivers are directly comparable within and across departments.
    """
    rows = []
    groups = [("All Departments", df)] + list(df.groupby("Department"))
    for dept, g in groups:
        y = g["AttritionFlag"]
        if y.nunique() < 2:
            continue
        usable = [f for f in features if g[f].nunique() > 1]
        X = StandardScaler().fit_transform(g[usable])
        # Moderate L2 regularisation keeps small departments (e.g. HR, n=63) stable.
        model = LogisticRegression(C=0.5, class_weight="balanced", max_iter=1000,
                                   random_state=SEED).fit(X, y)
        n_left = int(y.sum())
        reliability = "Low (small sample)" if (len(g) < 150 or n_left < 30) else "Good"
        for feat, coef in zip(usable, model.coef_.ravel()):
            rows.append({
                "Department": dept,
                "Feature": feat,
                "Label": FEATURE_LABELS.get(feat, feat),
                "Coefficient": coef,
                "OddsRatio": np.exp(coef),
                "Headcount": len(g),
                "Leavers": n_left,
                "Reliability": reliability,
            })
    return pd.DataFrame(rows)


def fairness_audit(df: pd.DataFrame, cutoff: float, base_rate: float,
                   score_col: str = "OOFRiskProb",
                   high_col: str = "AttritionRiskProb") -> pd.DataFrame:
    """
    Group-level fairness check of the risk score for each protected attribute.

    Per group:
      * ActualAttritionPct   - observed attrition (base rate the score should track)
      * AvgRiskScore         - mean deployed-model score
      * HighRiskPct          - share of ACTIVE employees flagged High (> 70%) -> the
                               "selection rate" for retention interventions
      * SelectionRatio       - HighRiskPct / highest group's HighRiskPct (four-fifths rule)
      * TPR / FPR            - on out-of-fold scores at `cutoff`: share of real leavers
                               caught, and share of stayers wrongly flagged (equal
                               opportunity / error-rate balance)
      * PredictedAttritionPct / CalibrationRatio - mean calibrated out-of-fold
                               probability vs real attrition (1.0 = the model scores
                               the group at its true rate). This is the primary test:
                               groups with different real attrition SHOULD be flagged
                               at different rates, so equal flag rates are not the goal.
    """
    rows = []
    for attribute, col in FAIRNESS_GROUPS.items():
        for group, g in df.groupby(col):
            act = g[g["Status"] == "Active"]
            left, stayed = g[g["AttritionFlag"] == 1], g[g["AttritionFlag"] == 0]
            rows.append({
                "Attribute": attribute,
                "Group": group,
                "Employees": len(g),
                "Leavers": len(left),
                "ActualAttritionPct": g["AttritionFlag"].mean() * 100,
                "AvgRiskScore": g[high_col].mean(),
                "HighRiskPct": (act[high_col] > HIGH_MIN).mean() * 100 if len(act) else np.nan,
                "TPR": (left[score_col] >= cutoff).mean() if len(left) else np.nan,
                "FPR": (stayed[score_col] >= cutoff).mean() if len(stayed) else np.nan,
                "PredictedAttritionPct": prior_correct(g[score_col].to_numpy(),
                                                       base_rate).mean() * 100,
            })
    out = pd.DataFrame(rows)
    by_attr = out.groupby("Attribute")
    max_rate = by_attr["HighRiskPct"].transform("max")
    max_attr = by_attr["ActualAttritionPct"].transform("max")
    out["SelectionRatio"] = np.where(max_rate > 0, out["HighRiskPct"] / max_rate, np.nan)
    # The same ratio for REAL attrition: if a group is flagged less because it really
    # leaves less, SelectionRatio ~ AttritionRatio and the gap is justified.
    out["AttritionRatio"] = np.where(max_attr > 0, out["ActualAttritionPct"] / max_attr, np.nan)
    out["TPRGap"] = out["TPR"] - by_attr["TPR"].transform("max")
    out["CalibrationRatio"] = np.where(out["ActualAttritionPct"] > 0,
                                       out["PredictedAttritionPct"] / out["ActualAttritionPct"],
                                       np.nan)
    out["FourFifthsFlag"] = out["SelectionRatio"] < FOUR_FIFTHS
    out["NeedsReview"] = ((out["CalibrationRatio"] < CALIBRATION_BAND[0])
                          | (out["CalibrationRatio"] > CALIBRATION_BAND[1])
                          | ((out["TPRGap"] < -TPR_GAP_LIMIT)
                             & (out["Leavers"] >= MIN_LEAVERS)))
    out["Assessment"] = out.apply(_assess_fairness_row, axis=1)
    return out


def _assess_fairness_row(r: pd.Series) -> str:
    """Plain-language verdict separating justified gaps from ones that need review."""
    notes = []
    pred, actual = r["PredictedAttritionPct"], r["ActualAttritionPct"]
    if r["CalibrationRatio"] < CALIBRATION_BAND[0]:
        notes.append(f"Under-scored: model predicts {pred:.1f}% vs real {actual:.1f}% — review")
    elif r["CalibrationRatio"] > CALIBRATION_BAND[1]:
        notes.append(f"Over-scored: model predicts {pred:.1f}% vs real {actual:.1f}% — review")
    if r["TPRGap"] < -TPR_GAP_LIMIT:
        if r["Leavers"] < MIN_LEAVERS:
            notes.append(f"catches {abs(r['TPRGap']):.0%} fewer leavers than best group "
                         f"(only {r['Leavers']} leavers — low confidence, monitor)")
        else:
            notes.append(f"catches {abs(r['TPRGap']):.0%} fewer leavers than best group "
                         "— review")
    if not notes and r["FourFifthsFlag"]:
        notes.append("Flag rate below four-fifths ratio, but calibration and leaver-catch "
                     "rate are within tolerance")
    return "; ".join(notes) if notes else "OK"


def group_calibration(df: pd.DataFrame, scores: np.ndarray, cutoff: float,
                      base_rate: float) -> pd.DataFrame:
    """Calibration ratio and TPR per protected group for an arbitrary score vector
    (used to compare model variants before/after a fairness mitigation)."""
    tmp = df[["AttritionFlag", *FAIRNESS_GROUPS.values()]].copy()
    tmp["s"] = scores
    tmp["cal"] = prior_correct(scores, base_rate)
    rows = []
    for attribute, col in FAIRNESS_GROUPS.items():
        for group, g in tmp.groupby(col):
            left = g[g["AttritionFlag"] == 1]
            rate = g["AttritionFlag"].mean()
            rows.append({"Attribute": attribute, "Group": group,
                         "CalibrationRatio": g["cal"].mean() / rate if rate > 0 else np.nan,
                         "TPR": (left["s"] >= cutoff).mean() if len(left) else np.nan})
    return pd.DataFrame(rows)


def proxy_decomposition(pipeline, df: pd.DataFrame, features: list[str], col: str,
                        group) -> pd.Series:
    """
    Exact decomposition of a linear model's score gap (mean log-odds, group minus everyone
    else) into per-feature contributions: coef_j * (mean scaled x_j | group - | rest).
    Large entries show which features carry protected-group signal into the score.
    """
    pre, model = pipeline.named_steps["preprocess"], pipeline.named_steps["model"]
    names = [n.split("__", 1)[-1] for n in pre.get_feature_names_out()]
    contrib = pd.DataFrame(pre.transform(df[features]) * model.coef_.ravel(),
                           columns=names, index=df.index)
    mask = df[col] == group
    gap = contrib[mask].mean() - contrib[~mask].mean()
    gap.index = [FEATURE_LABELS.get(n, n.replace("Department_", "Dept: ")) for n in gap.index]
    return gap


def savings_curve(y_true: np.ndarray, scores: np.ndarray, annual_salary: np.ndarray,
                  replacement_pct: float, cost_per_employee: float,
                  success_rate: float) -> pd.DataFrame:
    """
    Net savings of a targeted retention programme at every score threshold, computed on
    past (out-of-fold) outcomes:
        savings = sum over targeted real leavers of success_rate * replacement cost
        cost    = number targeted * cost_per_employee
    Replacement cost per person = annual salary * replacement_pct.
    """
    thresholds = np.round(np.arange(0.05, 0.96, 0.01), 2)
    replacement = annual_salary * replacement_pct
    rows = []
    for t in thresholds:
        targeted = scores >= t
        saved = (replacement * success_rate)[targeted & (y_true == 1)].sum()
        cost = targeted.sum() * cost_per_employee
        rows.append({"Threshold": t, "Targeted": int(targeted.sum()),
                     "LeaversCaught": int((targeted & (y_true == 1)).sum()),
                     "Savings": saved, "Cost": cost, "NetSavings": saved - cost})
    return pd.DataFrame(rows)


def explain_driver(feature: str, coef: float) -> str:
    """Wording for a feature that pushes risk UP given the sign of its coefficient."""
    if feature in DRIVER_LABELS:
        high, low = DRIVER_LABELS[feature]
        return high if coef > 0 else low
    return FEATURE_LABELS.get(feature, feature)
