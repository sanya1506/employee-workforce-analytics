"""
03_train_model.py
-----------------
Predictive attrition model on the IBM HR dataset.

  1. Primary model : Pipeline(StandardScaler + OneHotEncoder(drop='first'))
                     -> LogisticRegression(class_weight='balanced', max_iter=1000)
  2. Benchmark     : RandomForestClassifier(class_weight='balanced', random_state=42)
                     ROC-AUC / Precision / Recall / F1 side by side (20% hold-out)
  3. Threshold     : optimal cutoff via Youden's J (TPR - FPR) on out-of-fold scores
  4. Explainability: top 10 odds ratios (np.exp(coef)) + per-employee key drivers
  5. Past vs future: out-of-fold back-test on past leavers; risk scores, calibrated
                     probabilities and risk tiers for active employees
  6. Personas      : K-Means (k=3) on high-risk active employees -> RiskPersona
  7. Exports       : data/scored_employees.csv, data/model_metrics.json,
                     models/attrition_model.pkl (joblib)

Run from the project root (after 01 and 02):
    python src/03_train_model.py
"""

import json
import string

import joblib
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, classification_report, f1_score, precision_score,
    recall_score, roc_auc_score, roc_curve,
)
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

import workforce as wf

NUM = wf.MODEL_NUMERIC_FEATURES
CAT = wf.MODEL_CATEGORICAL_FEATURES
FEATURES = NUM + CAT


# --------------------------------------------------------------------------- #
# Model builders
# --------------------------------------------------------------------------- #
def build_preprocessor(num: list[str] = NUM) -> ColumnTransformer:
    return ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), num),
            ("cat", OneHotEncoder(drop="first", handle_unknown="ignore"), CAT),
        ],
        sparse_threshold=0.0,  # always dense output
    )


def build_logreg(num: list[str] = NUM) -> Pipeline:
    return Pipeline([
        ("preprocess", build_preprocessor(num)),
        ("model", LogisticRegression(class_weight="balanced", max_iter=1000,
                                     random_state=wf.SEED)),
    ])


def build_forest() -> Pipeline:
    return Pipeline([
        ("preprocess", build_preprocessor()),
        ("model", RandomForestClassifier(class_weight="balanced", random_state=wf.SEED)),
    ])


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def clean_feature_name(name: str) -> str:
    """'num__OverTimeFlag' -> 'OverTimeFlag'; 'cat__Department_Sales' -> 'Department: Sales'."""
    name = name.split("__", 1)[-1]
    for cat in CAT:
        if name.startswith(cat + "_"):
            return f"{cat}: {name[len(cat) + 1:]}"
    return name


def evaluate(name: str, y_true, proba, threshold: float = 0.5) -> dict:
    pred = (proba >= threshold).astype(int)
    return {
        "Model": name,
        "Threshold": round(threshold, 3),
        "ROC-AUC": roc_auc_score(y_true, proba),
        "Precision": precision_score(y_true, pred, zero_division=0),
        "Recall": recall_score(y_true, pred, zero_division=0),
        "F1-Score": f1_score(y_true, pred, zero_division=0),
        "Accuracy": accuracy_score(y_true, pred),
    }


def youden_threshold(y_true, proba) -> tuple[float, float, float]:
    """Cutoff maximising Youden's J = TPR - FPR. Returns (threshold, tpr, fpr)."""
    fpr, tpr, thresholds = roc_curve(y_true, proba)
    j = tpr - fpr
    best = int(np.argmax(j))
    return float(thresholds[best]), float(tpr[best]), float(fpr[best])


def coefficient_table(pipeline: Pipeline) -> pd.DataFrame:
    names = pipeline.named_steps["preprocess"].get_feature_names_out()
    coefs = pipeline.named_steps["model"].coef_.ravel()
    table = pd.DataFrame({"Feature": [clean_feature_name(n) for n in names],
                          "Coefficient": coefs})
    table["Label"] = table["Feature"].map(lambda f: wf.FEATURE_LABELS.get(f, f))
    table["OddsRatio"] = np.exp(table["Coefficient"])
    return table


def explain_drivers(pipeline: Pipeline, X: pd.DataFrame, top_n: int = 3) -> pd.Series:
    """Top-n features pushing each employee's log-odds UP (coef * transformed value)."""
    names = [clean_feature_name(n)
             for n in pipeline.named_steps["preprocess"].get_feature_names_out()]
    coefs = pipeline.named_steps["model"].coef_.ravel()
    contributions = pipeline.named_steps["preprocess"].transform(X) * coefs

    drivers = []
    for row in contributions:
        labels = []
        for idx in np.argsort(row)[::-1]:
            if row[idx] <= 0 or len(labels) == top_n:
                break
            feat = names[idx]
            if ": " in feat:  # one-hot department dummy
                labels.append(f"{feat.split(': ', 1)[1]} department")
            else:
                labels.append(wf.explain_driver(feat, coefs[idx]))
        drivers.append(", ".join(labels) if labels else "No dominant risk factor")
    return pd.Series(drivers, index=X.index)


def build_personas(high_risk: pd.DataFrame, k: int = 3) -> tuple[pd.Series, pd.DataFrame]:
    """
    K-Means on scaled persona features of high-risk active employees. Each cluster is
    named after the 3 features whose centroid deviates most from the high-risk average.
    """
    k = min(k, len(high_risk))
    if k < 2:
        return pd.Series("Single high-risk profile", index=high_risk.index), pd.DataFrame()

    scaled = StandardScaler().fit_transform(high_risk[wf.PERSONA_FEATURES])
    km = KMeans(n_clusters=k, random_state=wf.SEED, n_init=10).fit(scaled)
    centroids = pd.DataFrame(km.cluster_centers_, columns=wf.PERSONA_FEATURES)

    names = {}
    for cluster, centroid in centroids.iterrows():
        top = centroid.abs().sort_values(ascending=False).head(3).index
        words = [wf.PERSONA_WORDS[f][0 if centroid[f] > 0 else 1] for f in top]
        names[cluster] = f"Persona {string.ascii_uppercase[cluster]}: " + " · ".join(words)

    persona = pd.Series(km.labels_, index=high_risk.index).map(names)
    profile = (
        high_risk.assign(RiskPersona=persona)
        .groupby("RiskPersona")
        .agg(
            Employees=("EmployeeNumber", "count"),
            AvgRisk=("AttritionRiskProb", "mean"),
            MedianIncome=("MonthlyIncome", "median"),
            AvgAge=("Age", "mean"),
            AvgTenure=("YearsAtCompany", "mean"),
            OvertimePct=("OverTimeFlag", lambda s: s.mean() * 100),
            AvgSatisfaction=("SatisfactionIndex", "mean"),
            NoStockPct=("StockOptionLevel", lambda s: (s == 0).mean() * 100),
            TopDepartment=("Department", lambda s: s.mode().iloc[0]),
        )
        .reset_index()
    )
    return persona, profile


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def main() -> None:
    if not wf.RAW_PATH.exists():
        raise FileNotFoundError(f"{wf.RAW_PATH} not found. Run `python src/01_download_data.py` first.")

    df = wf.prepare(pd.read_csv(wf.RAW_PATH))
    X, y = df[FEATURES], df["AttritionFlag"]
    base_rate = float(y.mean())
    pd.set_option("display.width", 140)

    # ---- 1-2. Hold-out benchmark: Logistic Regression vs Random Forest ----- #
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, stratify=y, random_state=wf.SEED)
    logreg = build_logreg().fit(X_train, y_train)
    forest = build_forest().fit(X_train, y_train)
    lr_test = logreg.predict_proba(X_test)[:, 1]
    rf_test = forest.predict_proba(X_test)[:, 1]

    # ---- 3. Youden's J threshold on out-of-fold training predictions ------- #
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=wf.SEED)
    oof_train = cross_val_predict(build_logreg(), X_train, y_train, cv=cv,
                                  method="predict_proba")[:, 1]
    cutoff, cut_tpr, cut_fpr = youden_threshold(y_train, oof_train)

    benchmark = pd.DataFrame([
        evaluate("Logistic Regression", y_test, lr_test),
        evaluate("Logistic Regression (Youden cutoff)", y_test, lr_test, cutoff),
        evaluate("Random Forest", y_test, rf_test),
    ])

    print("=" * 76)
    print(f"MODEL BENCHMARK (20% stratified hold-out, n={len(X_test)}; "
          f"attrition base rate {base_rate:.1%})")
    print("=" * 76)
    print(benchmark.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    print(f"\nYouden's J optimal cutoff (out-of-fold on training data): {cutoff:.3f} "
          f"-> TPR {cut_tpr:.1%}, FPR {cut_fpr:.1%}, J = {cut_tpr - cut_fpr:.3f}")
    print("\nLogistic Regression classification report @ Youden cutoff:")
    print(classification_report(y_test, (lr_test >= cutoff).astype(int),
                                target_names=["Stayed", "Left"], digits=3))

    # ---- Fairness trade-off: what does excluding protected attributes cost? -- #
    protected_in_model = [f for f in wf.PROTECTED_FEATURES if f in df.columns and f != "IsMale"]
    num_with = NUM + protected_in_model
    X_with = df[num_with + CAT]
    auc_with_holdout = roc_auc_score(
        y_test, build_logreg(num_with).fit(X_with.loc[X_train.index], y_train)
        .predict_proba(X_with.loc[X_test.index])[:, 1])
    auc_with_cv = roc_auc_score(y, cross_val_predict(build_logreg(num_with), X_with, y, cv=cv,
                                                     method="predict_proba")[:, 1])
    auc_without_cv = roc_auc_score(y, cross_val_predict(build_logreg(), X, y, cv=cv,
                                                        method="predict_proba")[:, 1])
    print("=" * 76)
    print(f"FAIRNESS TRADE-OFF: protected attributes {protected_in_model} excluded from model")
    print("=" * 76)
    print(f"   ROC-AUC hold-out : with {auc_with_holdout:.3f} | without "
          f"{roc_auc_score(y_test, lr_test):.3f}")
    print(f"   ROC-AUC 5-fold CV: with {auc_with_cv:.3f} | without {auc_without_cv:.3f}  "
          f"(cost {auc_with_cv - auc_without_cv:+.3f})\n")

    # ---- Final model on all data ------------------------------------------ #
    final = build_logreg().fit(X, y)
    coefs = coefficient_table(final)

    # ---- 4. Odds ratios --------------------------------------------------- #
    top10 = coefs.reindex(coefs["Coefficient"].abs().sort_values(ascending=False).index).head(10)
    print("=" * 76)
    print("TOP 10 ODDS RATIOS (risk multiplier per +1 SD; per category vs baseline)")
    print("=" * 76)
    for r in top10.sort_values("OddsRatio", ascending=False).itertuples():
        direction = "raises" if r.OddsRatio > 1 else "lowers"
        print(f"   {r.Label:<28} OR = {r.OddsRatio:5.2f}  ({direction} odds of leaving "
              f"x{r.OddsRatio if r.OddsRatio > 1 else 1 / r.OddsRatio:.2f})")

    # ---- 5. Scoring: past back-test + future risk ------------------------- #
    scored = df.copy()
    # Out-of-fold scores: honest estimate of how the model would have ranked
    # each employee without having seen them (used for the past back-test).
    scored["OOFRiskProb"] = cross_val_predict(build_logreg(), X, y, cv=cv,
                                              method="predict_proba")[:, 1].round(4)
    # Deployed-model score (same model the dashboard simulator loads).
    scored["AttritionRiskProb"] = final.predict_proba(X)[:, 1].round(4)
    # Prior-corrected (calibrated) probability: summable into expected leavers.
    scored["ProjectedProbability"] = wf.prior_correct(
        scored["AttritionRiskProb"].to_numpy(), base_rate).round(4)
    scored["RiskTier"] = wf.assign_risk_tier(scored["AttritionRiskProb"])
    scored["FlaggedAtCutoff"] = (scored["AttritionRiskProb"] >= cutoff).astype(int)
    scored["KeyDrivers"] = explain_drivers(final, X)

    left = scored[scored["Status"] == "Left"]
    active = scored[scored["Status"] == "Active"]
    caught = (left["OOFRiskProb"] >= wf.LOW_MAX).mean()
    false_alarm = (active["OOFRiskProb"] > wf.HIGH_MIN).mean()

    # ---- 6. Personas for high-risk active employees ----------------------- #
    high_risk = active[active["AttritionRiskProb"] > wf.HIGH_MIN]
    persona, persona_profile = build_personas(high_risk)
    scored["RiskPersona"] = persona.reindex(scored.index)

    print("\n" + "=" * 76)
    print(f"RISK PERSONAS (K-Means, k=3, on {len(high_risk)} high-risk active employees)")
    print("=" * 76)
    if not persona_profile.empty:
        print(persona_profile.to_string(index=False, float_format=lambda v: f"{v:,.1f}"))

    # ---- Fairness audit of the deployed score ----------------------------- #
    audit = wf.fairness_audit(scored, cutoff, base_rate)
    lo, hi = wf.CALIBRATION_BAND
    print("\n" + "=" * 76)
    print(f"FAIRNESS AUDIT (calibration band {lo:.2f}-{hi:.2f}; TPR gap limit "
          f"{wf.TPR_GAP_LIMIT:.0%}; TPR/FPR out-of-fold @ {cutoff:.2f})")
    print("=" * 76)
    print(audit[["Attribute", "Group", "Employees", "ActualAttritionPct",
                 "PredictedAttritionPct", "CalibrationRatio", "HighRiskPct",
                 "SelectionRatio", "TPR", "FPR"]]
          .to_string(index=False, float_format=lambda v: f"{v:.2f}"))
    print("\nAssessment:")
    for r in audit.itertuples():
        print(f"   {r.Attribute}={r.Group}: {r.Assessment}")

    # ---- Mitigation evidence: raw career counts vs career-normalised rates -- #
    # Re-run the pre-mitigation feature set (raw NumCompaniesWorked and
    # YearsSinceLastPromotion instead of JobHopRate) with identical folds, so the
    # dashboard can show what the fix changed for each group.
    legacy_num = [f for f in NUM if f != "JobHopRate"] + wf.AGE_ACCUMULATING_FEATURES
    oof_legacy = cross_val_predict(build_logreg(legacy_num), df[legacy_num + CAT], y,
                                   cv=cv, method="predict_proba")[:, 1]
    before = wf.group_calibration(df, oof_legacy, cutoff, base_rate)
    after = wf.group_calibration(df, scored["OOFRiskProb"].to_numpy(), cutoff, base_rate)
    mitigation = before.merge(after, on=["Attribute", "Group"], suffixes=("Before", "After"))
    # Reference only (never deployed): a model that USES age, gender and marital status.
    # If a gap persists even here, it is not caused by proxies, and no lawful model on
    # these features can remove it.
    ref_num = NUM + wf.PROTECTED_FEATURES
    oof_ref = cross_val_predict(build_logreg(ref_num), df[ref_num + CAT], y, cv=cv,
                                method="predict_proba")[:, 1]
    ref = wf.group_calibration(df, oof_ref, cutoff, base_rate).rename(
        columns={"CalibrationRatio": "CalibrationRatioReference", "TPR": "TPRReference"})
    mitigation = mitigation.merge(ref, on=["Attribute", "Group"])
    auc_legacy = roc_auc_score(y, oof_legacy)
    auc_current = roc_auc_score(y, scored["OOFRiskProb"])
    print("\n" + "=" * 76)
    print("MITIGATION: career counts -> career-normalised rates (out-of-fold)")
    print("=" * 76)
    print(f"   CV ROC-AUC before {auc_legacy:.3f} -> after {auc_current:.3f}")
    print(mitigation.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    print("   (Tested and rejected: reweighing by gender — no effect, since no feature "
          "carries gender signal; adding JobRole — higher AUC but a wider gender TPR gap;"
          " neutralised protected attributes — lower AUC, worse <30 calibration.)")

    # ---- 7. Exports ------------------------------------------------------- #
    wf.MODEL_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(final, wf.MODEL_PATH)
    scored.to_csv(wf.SCORED_PATH, index=False)
    audit.to_csv(wf.FAIRNESS_PATH, index=False)

    metrics = {
        "dataset": "IBM HR Analytics Employee Attrition (Kaggle: pavansubhasht)",
        "n_employees": int(len(df)),
        "attrition_base_rate": round(base_rate, 4),
        "features_numeric": NUM,
        "features_categorical": CAT,
        "benchmark": benchmark.round(4).to_dict(orient="records"),
        "roc_auc_holdout": round(float(roc_auc_score(y_test, lr_test)), 4),
        "roc_auc_cv_full": round(float(roc_auc_score(y, scored["OOFRiskProb"])), 4),
        "protected_excluded": protected_in_model + ["IsMale"],
        "roc_auc_cv_with_protected": round(float(auc_with_cv), 4),
        "roc_auc_cv_without_protected": round(float(auc_without_cv), 4),
        "mitigation": {
            "description": "Replaced age-accumulating counts (NumCompaniesWorked, "
                           "YearsSinceLastPromotion) with career-normalised rates "
                           "(JobHopRate, PromotionGap).",
            "roc_auc_cv_before": round(float(auc_legacy), 4),
            "roc_auc_cv_after": round(float(auc_current), 4),
            "groups": mitigation.round(4).to_dict(orient="records"),
            "rejected": [
                "Reweighing by gender: no effect (no feature carries gender signal).",
                "Adding JobRole: higher AUC but widened the gender gap in leavers caught.",
                "Group-specific cutoffs: would use age/gender at decision time.",
                "Train with protected attributes, score them neutralised: lowered AUC "
                "and worsened under-30 calibration.",
            ],
        },
        "youden_cutoff": round(cutoff, 4),
        "youden_tpr": round(cut_tpr, 4),
        "youden_fpr": round(cut_fpr, 4),
        "backtest_leavers_flagged_medium_or_high": round(float(caught), 4),
        "backtest_active_flagged_high": round(float(false_alarm), 4),
        "risk_thresholds": {"low_max": wf.LOW_MAX, "high_min": wf.HIGH_MIN},
        "coefficients": coefs.round(4).to_dict(orient="records"),
        "personas": persona_profile.round(2).to_dict(orient="records"),
    }
    wf.METRICS_PATH.write_text(json.dumps(metrics, indent=2))

    print("\n" + "=" * 76)
    print("PAST vs FUTURE")
    print("=" * 76)
    print(f"Back-test: {caught:.1%} of the {len(left)} past leavers scored Medium/High "
          f"out-of-fold; {false_alarm:.1%} of stayers scored High.")
    print(f"Active employees: {len(active):,} | High risk: {len(high_risk)} | "
          f"expected departures (calibrated): {active['ProjectedProbability'].sum():.0f} "
          f"({active['ProjectedProbability'].mean():.1%})")
    print(active["RiskTier"].value_counts().reindex(wf.RISK_ORDER, fill_value=0).to_string())
    print(f"\nSaved -> {wf.SCORED_PATH.relative_to(wf.PROJECT_ROOT)}, "
          f"{wf.METRICS_PATH.relative_to(wf.PROJECT_ROOT)}, "
          f"{wf.MODEL_PATH.relative_to(wf.PROJECT_ROOT)}")


if __name__ == "__main__":
    main()
