# Employee Productivity & Workforce Analytics — IBM HR Attrition

Past attrition analysis, department-level drivers, future flight-risk prediction and
retention recommendations on the Kaggle dataset
[`pavansubhasht/ibm-hr-analytics-attrition-dataset`](https://www.kaggle.com/datasets/pavansubhasht/ibm-hr-analytics-attrition-dataset)
(1,470 employees, 16.1% attrition).

```
├── data/        # downloaded CSV + analysis outputs + scored_employees.csv
├── models/      # attrition_model.pkl (joblib)
├── src/
│   ├── workforce.py                # shared features, KPIs, statistical helpers
│   ├── 01_download_data.py         # Kaggle download + validation
│   ├── 02_correlation_analysis.py  # correlations, Cramér's V, dept regression, hypothesis tests
│   ├── 03_train_model.py           # LR vs RF, Youden cutoff, odds ratios, personas, scoring
│   └── app.py                      # Streamlit dashboard
└── requirements.txt
```

## Setup & run (Windows PowerShell)

Needs a Kaggle API token in `%USERPROFILE%\.kaggle\kaggle.json`
(kaggle.com → Settings → API → Create New Token).

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python src/01_download_data.py
python src/02_correlation_analysis.py
python src/03_train_model.py
streamlit run src/app.py
```

## KPIs & engineered features

| Name | Definition |
|---|---|
| Attrition Rate | Employees Left / Total Employees × 100 |
| Overtime Ratio | Employees on overtime / Total employees × 100 (dataset records overtime as Yes/No, not hours) |
| Risk Tier | Low < 40% · Medium 40–70% · High > 70% (class-balanced model score) |
| TenureRatio | YearsAtCompany / (TotalWorkingYears + 1) |
| RoleStagnation | YearsInCurrentRole / (YearsAtCompany + 1) |
| PromotionGap | YearsSinceLastPromotion / (YearsAtCompany + 1) |
| SatisfactionIndex | mean(Job, Environment, Relationship Satisfaction, WorkLifeBalance) |
| RelativePay | MonthlyIncome / median income of the same JobLevel |

## Model

- Primary: `StandardScaler` + `OneHotEncoder(drop='first')` → `LogisticRegression(class_weight='balanced', max_iter=1000)`;
  benchmarked against `RandomForestClassifier(class_weight='balanced', random_state=42)`.
- Optimal cutoff from Youden's J on out-of-fold training scores.
- **Past:** out-of-fold scores back-test how many actual leavers the model would have flagged.
- **Future:** active employees get a risk score (tiers), a calibrated probability (prior-corrected for the
  class weighting, so it sums to expected departures) and a K-Means `RiskPersona` if high-risk.
## Fairness

- Age, marital status and gender are **excluded from the risk score and personas** (they remain in the
  descriptive analysis, marked "protected"). Cost: 5-fold CV ROC-AUC 0.823 → 0.816.
- **Proxy fix:** raw career counts (`NumCompaniesWorked`, `YearsSinceLastPromotion`) grew with age and
  over-scored 40–49s, so the model uses career-normalised rates instead (`JobHopRate`, `PromotionGap`).
  CV ROC-AUC 0.816 → 0.819; 40–49 calibration 1.46× → 1.39×, under-30s 0.71× → 0.76×.
- **Audit** (`data/fairness_audit.csv`, dashboard Fairness Audit): primary test is **calibration**
  (predicted ÷ real attrition per group, band 0.80–1.25×); secondary is the share of leavers caught
  (within 10 pp of the best group; groups with < 30 leavers are marked low-confidence). The four-fifths
  ratio is shown for reference only, because groups with different real attrition should be flagged
  at different rates.
- **Residual gaps** (men's leaver-catch rate, 40–49 over-scoring, under-30 under-scoring, married
  leaver-catch rate) are checked against a non-deployed reference model that uses the protected
  attributes directly. The dashboard explains each one: either it persists even then (not
  proxy-driven), or it would close only by using age/gender in decisions. Tested and rejected:
  reweighing, adding JobRole, group-specific cutoffs, neutralised protected attributes.

## Retention ROI

Sidebar assumptions (replacement cost % of salary, promotion rise, overtime backfill cost, stock grant
cost, programme cost, success rate) drive:
- an ROI line on each recommendation and an ROI table (cost vs. replacement cost avoided, using the
  model's change in calibrated leaving probability);
- a **cost-based targeting cutoff**: the score threshold that maximises back-tested net savings of a
  retention programme, shown against the Youden and High-tier cutoffs.

## Notes

- The dataset has no productivity metric or overtime hours, so the productivity scatter from the
  synthetic version is replaced by income/job-role and overtime-split views.
