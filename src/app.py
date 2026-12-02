"""
app.py — Employee Productivity & Workforce Analytics (IBM HR Attrition dataset)
------------------------------------------------------------------------------
  Layer 1  Executive Overview        : past (observed) and future (predicted) KPIs
  Layer 2  Department Comparison &   : department KPIs, correlation analysis,
           Drivers ("Go Beyond What")  hypothesis tests, income box plot,
                                       department-level regression insights
  Layer 3  Risk Layer                : past vs projected attrition, risk tiers,
                                       personas, high-risk watchlist,
                                       what-if retention simulator, fairness audit
  Final    Actionable Recommendations with model-simulated impact, per-intervention
           ROI and a cost-based targeting cutoff (assumptions set in the sidebar)

Run from the project root (after 01, 02 and 03):
    streamlit run src/app.py
"""

import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent))
import workforce as wf  # noqa: E402

# --------------------------------------------------------------------------- #
# Constants
# --------------------------------------------------------------------------- #
RISK_COLORS = {"Low": "#2E9E6B", "Medium": "#E8A33D", "High": "#D64545"}
ATTRITION_COLORS = {"Yes": "#D64545", "No": "#3B6FB6"}
SERIES_COLORS = {"Attrition Rate %": "#D64545", "Overtime Ratio %": "#3B6FB6",
                 "Past Attrition %": "#7A8699", "Projected Attrition %": "#D64545"}

UNDERPAID_THRESHOLD = 0.90      # < 90% of job-level median income
STAGNATION_YEARS = 3            # 3+ years since last promotion
LOW_SATISFACTION = 2.5          # SatisfactionIndex on a 1-4 scale

st.set_page_config(page_title="Workforce Analytics", page_icon="📊", layout="wide")


# --------------------------------------------------------------------------- #
# Loaders
# --------------------------------------------------------------------------- #
# Each loader takes the file's modification time as an extra argument so the cache
# key changes whenever a pipeline script rewrites the file (e.g. after retraining
# while the dashboard is running).
def mtime(path: Path) -> float:
    return path.stat().st_mtime if path.exists() else 0.0


@st.cache_data(show_spinner=False)
def load_csv(path: Path, file_mtime: float) -> pd.DataFrame:
    return pd.read_csv(path)


@st.cache_data(show_spinner=False)
def load_metrics(path: Path, file_mtime: float) -> dict:
    return json.loads(path.read_text()) if path.exists() else {}


@st.cache_resource(show_spinner=False)
def load_model(path: Path, file_mtime: float):
    return joblib.load(path) if path.exists() else None


required = [wf.SCORED_PATH, wf.DEPT_DRIVERS_PATH, wf.METRICS_PATH]
if not all(p.exists() for p in required):
    st.error(
        "Pipeline outputs not found. From the project root, run:\n\n"
        "```\npython src/01_download_data.py\npython src/02_correlation_analysis.py\n"
        "python src/03_train_model.py\n```"
    )
    st.stop()

data = load_csv(wf.SCORED_PATH, mtime(wf.SCORED_PATH)).copy()
data["RiskTier"] = pd.Categorical(data["RiskTier"], categories=wf.RISK_ORDER, ordered=True)
dept_drivers = load_csv(wf.DEPT_DRIVERS_PATH, mtime(wf.DEPT_DRIVERS_PATH))
metrics = load_metrics(wf.METRICS_PATH, mtime(wf.METRICS_PATH))
model = load_model(wf.MODEL_PATH, mtime(wf.MODEL_PATH))
BASE_RATE = metrics.get("attrition_base_rate", float(data["AttritionFlag"].mean()))
MODEL_FEATURES = metrics.get("features_numeric", wf.MODEL_NUMERIC_FEATURES) + \
    metrics.get("features_categorical", wf.MODEL_CATEGORICAL_FEATURES)


# --------------------------------------------------------------------------- #
# Model helpers (simulator + recommendation impact)
# --------------------------------------------------------------------------- #
def score_rows(rows: pd.DataFrame) -> np.ndarray:
    """Re-derive engineered features from raw columns and score with the saved model."""
    features = wf.engineer_rowwise(rows)
    return model.predict_proba(features[MODEL_FEATURES])[:, 1]


def simulate(rows: pd.DataFrame, raise_pct: float = 0.0, overtime: str | None = None,
             stock_level: int | None = None, reset_promotion: bool = False) -> pd.DataFrame:
    """Apply retention interventions to raw employee rows (returns a modified copy)."""
    out = rows.copy()
    out["MonthlyIncome"] = out["MonthlyIncome"] * (1 + raise_pct / 100)
    if overtime is not None:
        out["OverTime"] = overtime
    if stock_level is not None:
        out["StockOptionLevel"] = stock_level
    if reset_promotion:
        out["YearsSinceLastPromotion"] = 0
    return out


def impact(rows: pd.DataFrame, **intervention) -> tuple[float, float, np.ndarray]:
    """
    (avg risk score before, avg risk score after, per-employee departures avoided).
    Departures avoided = drop in calibrated probability of leaving for each employee.
    """
    before = score_rows(rows)
    after = score_rows(simulate(rows, **intervention))
    avoided = wf.prior_correct(before, BASE_RATE) - wf.prior_correct(after, BASE_RATE)
    return before.mean(), after.mean(), avoided


def fmt_money(value: float) -> str:
    """Compact currency for metric cards: $1.2M, $275K, $940."""
    sign = "-" if value < 0 else ""
    v = abs(value)
    if v >= 1e6:
        return f"{sign}${v / 1e6:.1f}M"
    if v >= 1e3:
        return f"{sign}${v / 1e3:.0f}K"
    return f"{sign}${v:,.0f}"


def fmt_delta(value, baseline, suffix="", decimals=1, prefix=""):
    diff = value - baseline
    if abs(diff) < 10 ** (-decimals) / 2:
        return None
    return f"{'+' if diff > 0 else '-'}{prefix}{abs(diff):,.{decimals}f}{suffix} vs company"


# --------------------------------------------------------------------------- #
# Sidebar
# --------------------------------------------------------------------------- #
st.sidebar.header("Filters")
all_departments = sorted(data["Department"].unique())
selected = st.sidebar.multiselect(
    "Department", options=all_departments, default=all_departments,
    help="Every chart, KPI, test and recommendation updates to the selection.",
)

st.sidebar.divider()
st.sidebar.subheader("Model")
bench = {b["Model"]: b for b in metrics.get("benchmark", [])}
lr, rf = bench.get("Logistic Regression"), bench.get("Random Forest")
if lr and rf:
    m1, m2 = st.sidebar.columns(2)
    m1.metric("LogReg AUC", f"{lr['ROC-AUC']:.3f}")
    m2.metric("Forest AUC", f"{rf['ROC-AUC']:.3f}")
st.sidebar.caption(
    f"Primary model: class-balanced Logistic Regression. Youden-optimal cutoff "
    f"**{metrics.get('youden_cutoff', 0.5):.2f}**. Risk tiers: Low < 40% · Medium 40–70% · "
    f"High > 70%."
)
st.sidebar.caption("Data: IBM HR Analytics Employee Attrition & Performance (Kaggle).")

st.sidebar.divider()
with st.sidebar.expander("ROI assumptions", expanded=False):
    replacement_pct = st.slider(
        "Cost to replace a leaver (% of annual salary)", 20, 200, 50, step=5,
        help="Recruiting, onboarding and lost productivity. Published estimates range "
             "from ~50% to 200% of salary depending on role seniority.") / 100
    promo_raise = st.slider("Pay rise that comes with a promotion (%)", 0, 25, 10)
    ot_backfill_pct = st.slider(
        "Cost of backfilling removed overtime (% of annual salary)", 0, 50, 20,
        help="Extra hiring or contractor spend to absorb the work.") / 100
    stock_cost = st.number_input("Annual cost of a level-1 stock grant ($)", 0, 50_000,
                                 2_500, step=500)
    programme_cost = st.number_input(
        "Retention programme cost per targeted employee ($/yr)", 0, 20_000, 1_500, step=250,
        help="Stay interviews, coaching, manager time — used for the targeting cutoff.")
    success_rate = st.slider(
        "Would-be leavers retained by the programme (%)", 5, 80, 30,
        help="Share of targeted employees who would have left but stay because of it.") / 100
    st.caption("Departures avoided are treated as annual figures.")

if not selected:
    st.warning("Select at least one department in the sidebar.")
    st.stop()

df = data[data["Department"].isin(selected)].copy()
active = df[df["Status"] == "Active"].copy()
high_risk = active[active["AttritionRiskProb"] > wf.HIGH_MIN].sort_values(
    "AttritionRiskProb", ascending=False)
is_filtered = len(selected) < len(all_departments)

st.title("Employee Productivity & Workforce Analytics")
st.caption(f"Scope: **{'All departments' if not is_filtered else ', '.join(selected)}** · "
           f"{len(df):,} employees · IBM HR Attrition dataset")

# =========================================================================== #
# LAYER 1 — Executive Overview
# =========================================================================== #
st.header("1 · Executive Overview")

st.markdown("**Past — observed attrition**")
c1, c2, c3, c4 = st.columns(4)
c1.metric("Total Headcount", f"{len(df):,}",
          delta=f"{(df['Status'] == 'Left').sum():,} left", delta_color="off", border=True)
attr = wf.attrition_rate(df)
c2.metric("Attrition Rate", f"{attr:.1f}%",
          delta=fmt_delta(attr, wf.attrition_rate(data), " pp") if is_filtered else None,
          delta_color="inverse", border=True)
inc = df["MonthlyIncome"].mean()
c3.metric("Avg Monthly Income", f"${inc:,.0f}",
          delta=fmt_delta(inc, data["MonthlyIncome"].mean(), "", 0, "$") if is_filtered else None,
          border=True)
otr = wf.overtime_ratio(df)
c4.metric("Overtime Ratio", f"{otr:.1f}%",
          delta=fmt_delta(otr, wf.overtime_ratio(data), " pp") if is_filtered else None,
          delta_color="inverse", border=True,
          help="Share of employees working overtime (dataset records overtime as Yes/No).")

st.markdown("**Future — predicted risk for active employees**")
f1, f2, f3, f4 = st.columns(4)
f1.metric("Active Employees", f"{len(active):,}", border=True)
f2.metric("High-Risk (> 70%)", f"{len(high_risk):,}",
          delta=f"{len(high_risk) / max(len(active), 1):.1%} of active",
          delta_color="off", border=True)
proj = active["ProjectedProbability"].mean() * 100 if len(active) else 0.0
f3.metric("Projected Attrition Rate", f"{proj:.1f}%",
          delta=f"{proj - attr:+.1f} pp vs past", delta_color="inverse", border=True,
          help="Mean calibrated probability of leaving among active employees, over a "
               "horizon comparable to the historical data.")
f4.metric("Expected Departures", f"{active['ProjectedProbability'].sum():,.0f}",
          border=True, help="Sum of calibrated leaving probabilities of active employees.")

# =========================================================================== #
# LAYER 2 — Department Comparison & Drivers
# =========================================================================== #
st.header("2 · Department Comparison & Drivers")
st.caption("Beyond *what* the attrition rate is: *where* it concentrates, *what* "
           "correlates with it, and *which* differences are statistically real.")

tab_dept, tab_corr, tab_stats, tab_reg = st.tabs(
    ["Department comparison", "Correlation analysis", "Statistical tests",
     "Department regression"])

# ---- Department comparison ------------------------------------------------ #
with tab_dept:
    dept = pd.DataFrame([
        {"Department": d, "Headcount": len(g),
         "Attrition Rate %": wf.attrition_rate(g), "Overtime Ratio %": wf.overtime_ratio(g),
         "Avg Income": g["MonthlyIncome"].mean(),
         "Avg Satisfaction": g["SatisfactionIndex"].mean()}
        for d, g in df.groupby("Department")
    ]).sort_values("Attrition Rate %", ascending=False)

    left, right = st.columns(2)
    with left:
        long = dept.melt(id_vars="Department", value_vars=["Attrition Rate %", "Overtime Ratio %"],
                         var_name="Metric", value_name="Percent")
        fig = px.bar(long, x="Department", y="Percent", color="Metric", barmode="group",
                     text_auto=".1f", color_discrete_map=SERIES_COLORS,
                     title="Attrition Rate % vs Overtime Ratio % by Department")
        fig.update_traces(textposition="outside", cliponaxis=False)
        fig.update_layout(xaxis_title=None, yaxis_title="%", legend_title=None,
                          legend=dict(orientation="h", y=-0.15))
        st.plotly_chart(fig, width="stretch")
    with right:
        roles = (df.groupby(["JobRole", "Department"])["AttritionFlag"]
                 .agg(["mean", "size"]).reset_index())
        roles["Attrition Rate %"] = roles["mean"] * 100
        roles = roles.sort_values("Attrition Rate %")
        fig = px.bar(roles, x="Attrition Rate %", y="JobRole", color="Department",
                     orientation="h", text_auto=".1f", hover_data={"size": True},
                     title="Attrition Rate % by Job Role")
        fig.update_layout(yaxis_title=None, legend_title=None,
                          legend=dict(orientation="h", y=-0.15))
        st.plotly_chart(fig, width="stretch")

    # Attrition by overtime within each department: the clearest single lever.
    ot = (df.groupby(["Department", "OverTime"])["AttritionFlag"].mean() * 100).reset_index()
    ot.columns = ["Department", "OverTime", "Attrition Rate %"]
    fig = px.bar(ot, x="Department", y="Attrition Rate %", color="OverTime", barmode="group",
                 text_auto=".1f", color_discrete_map=ATTRITION_COLORS,
                 title="Attrition Rate % — Overtime vs No Overtime, by Department")
    fig.update_traces(textposition="outside", cliponaxis=False)
    fig.update_layout(xaxis_title=None, legend_title="Works overtime")
    st.plotly_chart(fig, width="stretch")

    st.dataframe(dept, hide_index=True, width="stretch", column_config={
        "Attrition Rate %": st.column_config.NumberColumn(format="%.1f%%"),
        "Overtime Ratio %": st.column_config.NumberColumn(format="%.1f%%"),
        "Avg Income": st.column_config.NumberColumn(format="$%.0f"),
        "Avg Satisfaction": st.column_config.NumberColumn(format="%.2f / 4"),
    })

# ---- Correlation analysis --------------------------------------------------- #
with tab_corr:
    corr = wf.attrition_correlations(df)
    if corr.empty:
        st.info("Need both leavers and stayers in the selection to compute correlations.")
    else:
        left, right = st.columns([1, 1])
        with left:
            top = corr.head(15).iloc[::-1].copy()
            top["Direction"] = np.where(top["r"] > 0, "Raises attrition", "Lowers attrition")
            top["Sig"] = np.where(top["Significant"], "p < 0.05", "not significant")
            fig = px.bar(top, x="r", y="Label", orientation="h", color="Direction",
                         color_discrete_map={"Raises attrition": "#D64545",
                                             "Lowers attrition": "#3B6FB6"},
                         text=top["r"].map(lambda v: f"{v:+.2f}"),
                         hover_data={"p_value": ":.2e", "Sig": True},
                         title="Top 15 Correlations with Attrition (point-biserial r)")
            fig.update_layout(yaxis_title=None, xaxis_title="r", legend_title=None,
                              legend=dict(orientation="h", y=-0.12), height=520)
            st.plotly_chart(fig, width="stretch")
        with right:
            feats = corr.head(10)["Feature"].tolist()
            mat = df[feats + ["AttritionFlag"]].corr()
            labels = [wf.FEATURE_LABELS.get(f, f) for f in feats] + ["Attrition"]
            fig = go.Figure(go.Heatmap(
                z=mat.values, x=labels, y=labels, zmin=-1, zmax=1,
                colorscale="RdBu_r", text=mat.values, texttemplate="%{text:.2f}",
                textfont=dict(size=10), colorbar=dict(title="r")))
            fig.update_layout(title="Correlation Matrix — Top 10 Drivers", height=520,
                              yaxis=dict(autorange="reversed"))
            st.plotly_chart(fig, width="stretch")

        n_sig = int(corr["Significant"].sum())
        st.caption(f"{n_sig} of {len(corr)} numeric features correlate significantly "
                   f"(p < 0.05) with attrition. Correlations near ±0.15–0.25 are typical "
                   f"for attrition: no single factor explains it, which is why the "
                   f"regression model combines them.")

        prof_feats = ["MonthlyIncome", "Age", "YearsAtCompany", "OverTimeFlag",
                      "SatisfactionIndex", "StockOptionLevel", "YearsSinceLastPromotion",
                      "DistanceFromHome", "PromotionGap", "TenureRatio"]
        profile = df.groupby("Attrition")[prof_feats].mean().T
        if {"Yes", "No"} <= set(profile.columns):
            profile = profile.rename(columns={"Yes": "Leavers (avg)", "No": "Stayers (avg)"})
            profile["Difference %"] = (profile["Leavers (avg)"] / profile["Stayers (avg)"] - 1) * 100
            profile.index = [wf.FEATURE_LABELS.get(i, i) for i in profile.index]
            st.markdown("**Leavers vs stayers profile (past)**")
            st.dataframe(profile, width="stretch", column_config={
                "Leavers (avg)": st.column_config.NumberColumn(format="%.2f"),
                "Stayers (avg)": st.column_config.NumberColumn(format="%.2f"),
                "Difference %": st.column_config.NumberColumn(format="%+.1f%%"),
            })

# ---- Statistical tests + income box plot ------------------------------------ #
with tab_stats:
    order = df.groupby("JobRole")["MonthlyIncome"].median().sort_values().index.tolist()
    fig = px.box(df, x="JobRole", y="MonthlyIncome", color="Attrition",
                 category_orders={"JobRole": order, "Attrition": ["No", "Yes"]},
                 color_discrete_map=ATTRITION_COLORS, points=False,
                 title="Monthly Income by Job Role, split by Attrition")
    fig.update_layout(xaxis_title=None, yaxis_title="Monthly Income ($)",
                      legend_title="Left company", height=480)
    st.plotly_chart(fig, width="stretch")

    tests = wf.statistical_tests(df)
    if tests.empty:
        st.info("Not enough leavers and stayers in the selection to run tests.")
    else:
        sig = tests[tests["Significant"]].sort_values("p_value")
        st.markdown(f"**Statistically significant drivers (p < {wf.ALPHA})** — "
                    f"{len(sig)} of {len(tests)} tests")
        st.dataframe(
            sig[["Feature", "Test", "p_value", "Finding"]], hide_index=True, width="stretch",
            column_config={
                "p_value": st.column_config.NumberColumn("p-value", format="%.2e"),
                "Finding": st.column_config.TextColumn(width="large"),
            })
        not_sig = tests[~tests["Significant"]]["Feature"].tolist()
        st.caption("Chi-square: categorical vs Attrition. Mann-Whitney U: leavers vs stayers "
                   "(non-parametric, robust to skewed income/tenure). "
                   + (f"Not significant in this selection: {', '.join(not_sig)}."
                      if not_sig else "All tested drivers are significant in this selection."))

# ---- Department regression ------------------------------------------------- #
with tab_reg:
    regs = dept_drivers[dept_drivers["Department"].isin(["All Departments"] + selected)].copy()
    # Protected attributes are kept here for descriptive insight only (not in the risk score).
    is_protected = regs["Feature"].isin(wf.PROTECTED_FEATURES)
    regs.loc[is_protected, "Label"] = regs.loc[is_protected, "Label"] + " (protected)"
    order_feats = (regs[regs["Department"] == "All Departments"]
                   .sort_values("Coefficient")["Label"].tolist())
    coef_mat = regs.pivot(index="Label", columns="Department", values="Coefficient")
    coef_mat = coef_mat.reindex(order_feats)
    cols = ["All Departments"] + [d for d in selected if d in coef_mat.columns]
    coef_mat = coef_mat[cols]
    or_mat = np.exp(coef_mat)
    fig = go.Figure(go.Heatmap(
        z=coef_mat.values, x=cols, y=coef_mat.index, zmid=0, colorscale="RdBu_r",
        text=or_mat.values, texttemplate="OR %{text:.2f}", textfont=dict(size=11),
        colorbar=dict(title="log-odds<br>per +1 SD")))
    fig.update_layout(title="Department-Level Logistic Regression — Odds Ratio per +1 SD "
                            "(red = raises attrition)", height=620)
    st.plotly_chart(fig, width="stretch")
    st.caption("Rows marked *(protected)* are shown to explain patterns only. They are "
               "excluded from the risk score, personas and recommendations.")

    cards = st.columns(len(selected))
    for col, d in zip(cards, selected):
        g = regs[regs["Department"] == d].sort_values("Coefficient", ascending=False)
        sub = df[df["Department"] == d]
        with col.container(border=True):
            st.markdown(f"#### {d}")
            st.caption(f"{len(sub)} employees · attrition {wf.attrition_rate(sub):.1f}% · "
                       f"overtime {wf.overtime_ratio(sub):.1f}%")
            st.markdown("**Top risk drivers**")
            g = g[~g["Feature"].isin(wf.PROTECTED_FEATURES)]  # actionable drivers only
            for r in g.head(3).itertuples():
                st.markdown(f"- {r.Label}: odds ×{r.OddsRatio:.2f} per +1 SD")
            st.markdown("**Top protective factors**")
            for r in g.tail(2).iloc[::-1].itertuples():
                st.markdown(f"- {r.Label}: odds ×{r.OddsRatio:.2f} per +1 SD")
            if not g.empty and g["Reliability"].iloc[0] != "Good":
                st.caption(f"⚠️ {g['Reliability'].iloc[0]}: {g['Headcount'].iloc[0]} employees, "
                           f"{g['Leavers'].iloc[0]} leavers — treat as directional.")

# =========================================================================== #
# LAYER 3 — Risk Layer: past vs future, personas, watchlist, simulator
# =========================================================================== #
st.header("3 · Flight-Risk Layer (Active Employees)")

if active.empty:
    st.info("No active employees in the current selection.")
else:
    left, right = st.columns([3, 2])
    with left:
        pv = pd.DataFrame([
            {"Department": d,
             "Past Attrition %": wf.attrition_rate(g),
             "Projected Attrition %": g.loc[g["Status"] == "Active",
                                            "ProjectedProbability"].mean() * 100}
            for d, g in df.groupby("Department")
        ]).melt(id_vars="Department", var_name="Period", value_name="Percent")
        fig = px.bar(pv, x="Department", y="Percent", color="Period", barmode="group",
                     text_auto=".1f", color_discrete_map=SERIES_COLORS,
                     title="Past (observed) vs Projected (active employees) Attrition %")
        fig.update_traces(textposition="outside", cliponaxis=False)
        fig.update_layout(xaxis_title=None, yaxis_title="%", legend_title=None,
                          legend=dict(orientation="h", y=-0.15))
        st.plotly_chart(fig, width="stretch")
    with right:
        tiers = active["RiskTier"].value_counts().reindex(wf.RISK_ORDER, fill_value=0).reset_index()
        tiers.columns = ["RiskTier", "Employees"]
        fig = px.pie(tiers, names="RiskTier", values="Employees", hole=0.55, color="RiskTier",
                     color_discrete_map=RISK_COLORS, category_orders={"RiskTier": wf.RISK_ORDER},
                     title="Active Employees by Risk Tier")
        fig.update_traces(textinfo="value+percent", sort=False)
        fig.update_layout(annotations=[dict(text=f"{len(active):,}<br>active", x=0.5, y=0.5,
                                            font_size=16, showarrow=False)],
                          legend=dict(orientation="h", y=-0.05, x=0.5, xanchor="center"))
        st.plotly_chart(fig, width="stretch")

    left_past = df[df["Status"] == "Left"]
    b1, b2, b3 = st.columns(3)
    if len(left_past):
        b1.metric("Back-test: past leavers flagged",
                  f"{(left_past['OOFRiskProb'] >= wf.LOW_MAX).mean():.0%}",
                  help="Share of employees who actually left whose out-of-fold score was "
                       "Medium or High — the model had not seen them during training.")
    b2.metric("Hold-out ROC-AUC", f"{metrics.get('roc_auc_holdout', float('nan')):.3f}")
    b3.metric("Flagged at Youden cutoff (active)", f"{int(active['FlaggedAtCutoff'].sum()):,}",
              help=f"Active employees with risk ≥ {metrics.get('youden_cutoff', 0.5):.2f}, "
                   "the cutoff balancing true- and false-positive rates.")

    # ---- Personas ---------------------------------------------------------- #
    st.subheader("High-Risk Personas (K-Means)")
    personas = high_risk.dropna(subset=["RiskPersona"])
    if personas.empty:
        st.success("No high-risk active employees in this selection.")
    else:
        prof = personas.groupby("RiskPersona").agg(
            Employees=("EmployeeNumber", "count"),
            AvgRisk=("AttritionRiskProb", "mean"),
            MedianIncome=("MonthlyIncome", "median"),
            AvgAge=("Age", "mean"),
            AvgTenure=("YearsAtCompany", "mean"),
            OvertimePct=("OverTimeFlag", lambda s: s.mean() * 100),
            AvgSatisfaction=("SatisfactionIndex", "mean"),
            NoStockPct=("StockOptionLevel", lambda s: (s == 0).mean() * 100),
        ).reset_index()
        st.dataframe(prof, hide_index=True, width="stretch", column_config={
            "RiskPersona": st.column_config.TextColumn("Persona", width="large"),
            "AvgRisk": st.column_config.ProgressColumn("Avg Risk", min_value=0.0,
                                                       max_value=1.0, format="percent"),
            "MedianIncome": st.column_config.NumberColumn("Median Income", format="$%.0f"),
            "AvgAge": st.column_config.NumberColumn("Avg Age", format="%.1f"),
            "AvgTenure": st.column_config.NumberColumn("Avg Tenure (yrs)", format="%.1f"),
            "OvertimePct": st.column_config.NumberColumn("On Overtime", format="%.0f%%"),
            "AvgSatisfaction": st.column_config.NumberColumn("Satisfaction", format="%.2f / 4"),
            "NoStockPct": st.column_config.NumberColumn("No Stock Options", format="%.0f%%"),
        })
        st.caption("Personas are clustered on all high-risk active employees company-wide; "
                   "names describe how each cluster differs from the high-risk average.")

    # ---- Watchlist --------------------------------------------------------- #
    st.subheader(f"High-Risk Watchlist · {len(high_risk):,} employees (> 70%)")
    if not high_risk.empty:
        watch = high_risk[[
            "EmployeeNumber", "Department", "JobRole", "AttritionRiskProb",
            "ProjectedProbability", "RiskPersona", "KeyDrivers", "OverTime", "MonthlyIncome",
            "RelativePay", "YearsSinceLastPromotion", "StockOptionLevel", "SatisfactionIndex",
            "YearsAtCompany",
        ]].copy()
        watch["RelativePay"] *= 100
        st.dataframe(watch, hide_index=True, width="stretch", height=380, column_config={
            "EmployeeNumber": st.column_config.NumberColumn("Employee #", format="%d",
                                                            pinned=True),
            "AttritionRiskProb": st.column_config.ProgressColumn(
                "Risk Score", min_value=0.0, max_value=1.0, format="percent"),
            "ProjectedProbability": st.column_config.NumberColumn(
                "Calibrated P(leave)", format="percent"),
            "RiskPersona": st.column_config.TextColumn("Persona"),
            "KeyDrivers": st.column_config.TextColumn("Key Drivers", width="large"),
            "MonthlyIncome": st.column_config.NumberColumn("Income", format="$%d"),
            "RelativePay": st.column_config.NumberColumn("Pay vs Level Median", format="%.0f%%"),
            "YearsSinceLastPromotion": st.column_config.NumberColumn("Yrs Since Promo"),
            "StockOptionLevel": st.column_config.NumberColumn("Stock Lvl"),
            "SatisfactionIndex": st.column_config.NumberColumn("Satisfaction", format="%.2f"),
            "YearsAtCompany": st.column_config.NumberColumn("Tenure"),
        })
        st.download_button("Download watchlist (CSV)",
                           data=high_risk.to_csv(index=False).encode("utf-8"),
                           file_name="high_risk_watchlist.csv", mime="text/csv")

    # ---- What-if retention simulator --------------------------------------- #
    st.subheader("What-If Retention Simulator")
    if model is None:
        st.warning("models/attrition_model.pkl not found — run `python src/03_train_model.py`.")
    else:
        candidates = active.sort_values("AttritionRiskProb", ascending=False)
        lookup = candidates.set_index("EmployeeNumber")
        emp_id = st.selectbox(
            "Active employee (sorted by risk)",
            options=candidates["EmployeeNumber"].tolist(),
            format_func=lambda e: (f"#{e} · {lookup.at[e, 'JobRole']} · "
                                   f"{lookup.at[e, 'AttritionRiskProb']:.0%} risk"),
        )
        emp = candidates[candidates["EmployeeNumber"] == emp_id]
        row = emp.iloc[0]

        controls, results = st.columns([1, 1])
        with controls:
            with st.container(border=True):
                st.caption(
                    f"{row['Department']} · {row['JobRole']} · age {row['Age']} · "
                    f"{row['YearsAtCompany']} yrs tenure · income ${row['MonthlyIncome']:,} · "
                    f"overtime {row['OverTime']} · stock level {row['StockOptionLevel']} · "
                    f"{row['YearsSinceLastPromotion']} yrs since promotion"
                )
                st.markdown(f"**Key risk drivers:** {row['KeyDrivers']}")
                raise_pct = st.slider("Salary raise (%)", 0, 30, 0, step=1,
                                      key=f"raise_{emp_id}")
                overtime = "Yes" if st.toggle("Works overtime", value=row["OverTime"] == "Yes",
                                              key=f"ot_{emp_id}") else "No"
                stock = st.slider("Stock option level", 0, 3, int(row["StockOptionLevel"]),
                                  key=f"stock_{emp_id}")
                already_promoted = int(row["YearsSinceLastPromotion"]) == 0
                promote = st.checkbox(
                    "Promote now (already promoted this year)" if already_promoted else
                    f"Promote now (reset years since promotion from "
                    f"{row['YearsSinceLastPromotion']} to 0)",
                    key=f"promo_{emp_id}", disabled=already_promoted)
            st.caption("Levers only move the score when they address this employee's own "
                       "drivers — e.g. removing overtime does nothing for someone not on it.")

        original = float(score_rows(emp)[0])
        simulated = float(score_rows(simulate(emp, raise_pct=raise_pct, overtime=overtime,
                                              stock_level=stock, reset_promotion=promote))[0])
        tier = lambda p: wf.assign_risk_tier(pd.Series([p])).iloc[0]  # noqa: E731
        with results:
            r1, r2 = st.columns(2)
            r1.metric("Original risk", f"{original:.1%}", delta=f"{tier(original)} tier",
                      delta_color="off", border=True)
            r2.metric("Simulated risk", f"{simulated:.1%}",
                      delta=f"{(simulated - original) * 100:+.1f} pp · {tier(simulated)} tier",
                      delta_color="inverse", border=True)
            fig = go.Figure(go.Bar(
                x=["Original", "Simulated"], y=[original * 100, simulated * 100],
                marker_color=[RISK_COLORS[tier(original)], RISK_COLORS[tier(simulated)]],
                text=[f"{original:.1%}", f"{simulated:.1%}"], textposition="outside"))
            fig.add_hline(y=wf.HIGH_MIN * 100, line_dash="dot", annotation_text="High risk 70%")
            fig.add_hline(y=wf.LOW_MAX * 100, line_dash="dot", annotation_text="Medium 40%")
            fig.update_layout(yaxis=dict(range=[0, 105], title="Risk score %"), height=300,
                              margin=dict(t=20, b=20))
            st.plotly_chart(fig, width="stretch")
            cal_o = wf.prior_correct(np.array([original]), BASE_RATE)[0]
            cal_s = wf.prior_correct(np.array([simulated]), BASE_RATE)[0]
            st.caption(f"Calibrated probability of leaving: {cal_o:.1%} → {cal_s:.1%}. "
                       "Scored live with models/attrition_model.pkl; effects are model "
                       "associations, not guaranteed causal outcomes.")


# ---- Fairness audit -------------------------------------------------------- #
st.subheader("Fairness Audit")
cutoff = metrics.get("youden_cutoff", 0.5)
audit = wf.fairness_audit(df, cutoff, BASE_RATE)
lo, hi = wf.CALIBRATION_BAND
auc_with = metrics.get("roc_auc_cv_with_protected")
auc_without = metrics.get("roc_auc_cv_without_protected")
st.caption(
    "Age, marital status and gender are excluded from the risk score"
    + (f" (cross-validated ROC-AUC {auc_with:.3f} with them → {auc_without:.3f} without)"
       if auc_with and auc_without else "")
    + f". **Primary test — calibration:** each group's predicted attrition should be "
      f"{lo:.2f}–{hi:.2f}× its real attrition. Groups that really leave at different rates "
      f"*should* be flagged at different rates, so equal flag rates are not the goal. "
      f"**Secondary — leavers caught (TPR):** within {wf.TPR_GAP_LIMIT:.0%} of the best "
      f"group. The four-fifths selection ratio is shown for reference."
)
attr = st.radio("Protected attribute", list(wf.FAIRNESS_GROUPS), horizontal=True)
attr_col = wf.FAIRNESS_GROUPS[attr]
attr_word = {"Gender": "gender", "Age Band": "age",
             "Marital Status": "marital status"}[attr]
sub = audit[audit["Attribute"] == attr]
left, right = st.columns([2, 3])
with left:
    bars = sub.melt(id_vars="Group",
                    value_vars=["ActualAttritionPct", "PredictedAttritionPct", "HighRiskPct"],
                    var_name="Measure", value_name="Percent")
    bars["Measure"] = bars["Measure"].map({
        "ActualAttritionPct": "Real attrition %",
        "PredictedAttritionPct": "Predicted attrition %",
        "HighRiskPct": "Flagged High % (active)"})
    fig = px.bar(bars, x="Group", y="Percent", color="Measure", barmode="group",
                 text_auto=".1f",
                 color_discrete_map={"Real attrition %": "#7A8699",
                                     "Predicted attrition %": "#3B6FB6",
                                     "Flagged High % (active)": "#D64545"},
                 title=f"Real vs predicted attrition by {attr}")
    fig.update_traces(textposition="outside", cliponaxis=False)
    fig.update_layout(xaxis_title=None, yaxis_title="%", legend_title=None,
                      legend=dict(orientation="h", y=-0.2))
    st.plotly_chart(fig, width="stretch")
with right:
    st.dataframe(
        sub[["Group", "Employees", "Leavers", "ActualAttritionPct", "PredictedAttritionPct",
             "CalibrationRatio", "TPR", "FPR", "SelectionRatio", "Assessment"]],
        hide_index=True, width="stretch",
        column_config={
            "ActualAttritionPct": st.column_config.NumberColumn("Real", format="%.1f%%"),
            "PredictedAttritionPct": st.column_config.NumberColumn("Predicted",
                                                                   format="%.1f%%"),
            "CalibrationRatio": st.column_config.NumberColumn(
                "Calibration", format="%.2f×",
                help="Predicted ÷ real attrition. 1.00 = scored at its true rate."),
            "TPR": st.column_config.NumberColumn("Leavers Caught", format="percent"),
            "FPR": st.column_config.NumberColumn("False Alarms", format="percent"),
            "SelectionRatio": st.column_config.NumberColumn("4/5 Ratio", format="%.2f"),
            "Assessment": st.column_config.TextColumn(width="large"),
        })

needs_review = audit[audit["NeedsReview"]]
if needs_review.empty:
    st.success("All groups are within the calibration band and leaver-catch tolerance.")
else:
    st.warning(
        "**Residual gaps (see below for cause and controls):**\n\n" + "\n".join(
            f"- **{r.Attribute} = {r.Group}**: {r.Assessment}"
            for r in needs_review.itertuples()))

mit = metrics.get("mitigation")
with st.expander("What was fixed, what remains, and why", expanded=False):
    if mit:
        st.markdown(f"**Fix applied:** {mit['description']} Cross-validated ROC-AUC "
                    f"{mit['roc_auc_cv_before']:.3f} → {mit['roc_auc_cv_after']:.3f}.")
        mg = pd.DataFrame(mit["groups"])
        mg = mg[mg["Attribute"] == attr]
        st.dataframe(
            mg[["Group", "CalibrationRatioBefore", "CalibrationRatioAfter",
                "CalibrationRatioReference", "TPRBefore", "TPRAfter", "TPRReference"]],
            hide_index=True, width="stretch",
            column_config={
                "CalibrationRatioBefore": st.column_config.NumberColumn(
                    "Calibration before", format="%.2f×"),
                "CalibrationRatioAfter": st.column_config.NumberColumn(
                    "Calibration now", format="%.2f×"),
                "CalibrationRatioReference": st.column_config.NumberColumn(
                    "Calibration if model used " + attr_word, format="%.2f×",
                    help="Reference model that uses age, gender and marital status "
                         "directly. Not deployable; shows which gaps are proxy-driven."),
                "TPRBefore": st.column_config.NumberColumn("Caught before", format="percent"),
                "TPRAfter": st.column_config.NumberColumn("Caught now", format="percent"),
                "TPRReference": st.column_config.NumberColumn("Caught if used",
                                                              format="percent"),
            })
        st.caption("Company-wide, out-of-fold. Calibration bands apply to the 'now' column.")

        # Explain each residual gap with the reference model's evidence.
        notes = []
        for r in mg.itertuples():
            now_bad = not (lo <= r.CalibrationRatioAfter <= hi)
            ref_bad = not (lo <= r.CalibrationRatioReference <= hi)
            tpr_gap_now = mg["TPRAfter"].max() - r.TPRAfter
            tpr_gap_ref = mg["TPRReference"].max() - r.TPRReference
            if now_bad and ref_bad:
                notes.append(f"**{r.Group}** stays mis-calibrated even when the model sees "
                             f"{attr_word} directly ({r.CalibrationRatioReference:.2f}×), so "
                             "the gap is **not proxy-driven**: this group's attrition differs "
                             "for reasons the HR data does not record.")
            elif now_bad:
                notes.append(f"**{r.Group}**: the gap would close only by using "
                             f"{attr_word} directly ({r.CalibrationRatioReference:.2f}×), "
                             "which is not lawful for these decisions.")
            elif tpr_gap_now > wf.TPR_GAP_LIMIT and tpr_gap_ref <= wf.TPR_GAP_LIMIT:
                notes.append(f"**{r.Group}** is calibrated, but its leavers are caught less "
                             f"often ({tpr_gap_now:.0%} behind); the gap closes only with "
                             f"{attr_word} in the model, so the drivers of these leavers "
                             "are not in the data.")
            elif tpr_gap_now > wf.TPR_GAP_LIMIT:
                notes.append(f"**{r.Group}** is calibrated, but its leavers are caught less "
                             f"often ({tpr_gap_now:.0%} behind) — even with {attr_word} in "
                             f"the model ({tpr_gap_ref:.0%} behind), so the gap is **not "
                             "proxy-driven**: these leavers look like stayers on every "
                             "recorded factor.")
        if notes:
            st.markdown("**Why the remaining gaps can't be removed lawfully:**\n\n"
                        + "\n".join(f"- {n}" for n in notes))
        st.markdown("**Also tested and rejected:**\n\n"
                    + "\n".join(f"- {x}" for x in mit.get("rejected", [])))

    # Proxy decomposition for one group of the selected attribute.
    if model is not None:
        groups_here = sorted(df[attr_col].unique())
        if len(groups_here) > 1:
            grp = st.selectbox(f"{attr} group to decompose",
                               groups_here, key=f"proxy_{attr}")
            gap = wf.proxy_decomposition(model, df, MODEL_FEATURES, attr_col, grp)
            top = gap.reindex(gap.abs().sort_values(ascending=False).index).head(8)[::-1]
            fig = go.Figure(go.Bar(
                x=top.values, y=top.index, orientation="h",
                marker_color=np.where(top.values > 0, "#D64545", "#3B6FB6"),
                text=[f"{v:+.2f}" for v in top.values], textposition="auto"))
            fig.update_layout(
                title=f"Score gap for {attr} = {grp} vs everyone else "
                      f"(total {gap.sum():+.2f} log-odds)",
                xaxis_title="Contribution to mean log-odds gap", height=340,
                margin=dict(t=50, b=30))
            st.plotly_chart(fig, width="stretch")
            st.caption("Exact decomposition of the linear score: red bars raise this group's "
                       "scores relative to others. Small bars mean no feature is acting as a "
                       "strong stand-in for the attribute.")

    st.markdown(
        "**Process controls for residual gaps:**\n\n"
        "- **Over-scored groups:** use the score only to *offer* support; never for actions "
        "that could disadvantage someone.\n"
        "- **Under-scored groups:** don't rely on the score alone; include them in broad "
        "engagement and stay-interview programmes.\n"
        "- **Human review** of every watchlist decision; **legal/HR sign-off** before any "
        "group-specific cutoff.\n"
        "- **Re-run this audit after every retrain**, and add non-protected data that "
        "explains the gaps (career-development needs, manager quality) as it becomes "
        "available.")

# =========================================================================== #
# FINAL — Actionable Recommendations with ROI
# =========================================================================== #
st.header("Actionable Recommendations")
recs, roi_rows = [], []


def annual_salary(rows: pd.DataFrame) -> pd.Series:
    return rows["MonthlyIncome"] * 12


def roi_text(name: str, rows: pd.DataFrame, cost: float, avoided: np.ndarray) -> str:
    """Record an intervention's ROI and return a one-line summary for its recommendation."""
    savings = float((avoided * annual_salary(rows).to_numpy() * replacement_pct).sum())
    roi = savings / cost if cost > 0 else np.nan
    roi_rows.append({
        "Intervention": name, "Employees": len(rows), "Annual Cost": cost,
        "Departures Avoided": float(avoided.sum()), "Replacement Cost Avoided": savings,
        "Net Benefit": savings - cost, "ROI": roi,
    })
    verdict = "pays for itself" if savings >= cost else "does not pay back on retention alone"
    return (f" **ROI:** ≈ ${cost:,.0f}/yr cost vs ≈ ${savings:,.0f} replacement cost avoided "
            f"→ **{roi:.1f}×**, {verdict}." if cost > 0 else "")


# 1) Overtime --------------------------------------------------------------- #
ot_yes = df[df["OverTime"] == "Yes"]
ot_no = df[df["OverTime"] == "No"]
hr_ot = high_risk[high_risk["OverTime"] == "Yes"]
if len(ot_yes) and len(ot_no):
    gaps = {d: wf.attrition_rate(g[g["OverTime"] == "Yes"]) - wf.attrition_rate(g[g["OverTime"] == "No"])
            for d, g in df.groupby("Department")
            if (g["OverTime"] == "Yes").any() and (g["OverTime"] == "No").any()}
    worst = max(gaps, key=gaps.get) if gaps else None
    text = (f"**Cap and redistribute overtime{f', starting in {worst}' if worst else ''}.** "
            f"Employees on overtime left at **{wf.attrition_rate(ot_yes):.1f}%** vs "
            f"**{wf.attrition_rate(ot_no):.1f}%** without it"
            + (f"; the gap is widest in {worst} (**{gaps[worst]:+.1f} pp**)" if worst else "") + ".")
    if model is not None and len(hr_ot):
        b, a, avoided = impact(hr_ot, overtime="No")
        text += (f" Removing overtime for the **{len(hr_ot)}** high-risk employees who work it "
                 f"cuts their average risk score from **{b:.0%} to {a:.0%}** "
                 f"(≈ **{avoided.sum():.1f}** fewer departures).")
        text += roi_text("Remove overtime", hr_ot,
                         float(annual_salary(hr_ot).sum() * ot_backfill_pct), avoided)
    recs.append(text)

# 2) Compensation ----------------------------------------------------------- #
underpaid = high_risk[high_risk["RelativePay"] < UNDERPAID_THRESHOLD]
if len(underpaid):
    level_median = data.groupby("JobLevel")["MonthlyIncome"].median()
    target = underpaid["JobLevel"].map(level_median)
    monthly_gap = (target - underpaid["MonthlyIncome"]).clip(lower=0)
    text = (f"**Bring under-market high-risk staff to their pay band.** **{len(underpaid)}** "
            f"high-risk employees earn below {UNDERPAID_THRESHOLD:.0%} of their job-level median.")
    if model is not None:
        raise_each = ((target / underpaid["MonthlyIncome"] - 1) * 100).clip(lower=0)
        b, a, avoided = impact(underpaid, raise_pct=raise_each)
        text += (f" Raising each to the median (median rise {raise_each.median():.0f}%) moves "
                 f"average risk **{b:.0%} → {a:.0%}**.")
        text += roi_text("Pay to job-level median", underpaid,
                         float(monthly_gap.sum() * 12), avoided)
    recs.append(text)

# 3) Promotions ------------------------------------------------------------- #
stuck = high_risk[high_risk["YearsSinceLastPromotion"] >= STAGNATION_YEARS]
if len(stuck):
    text = (f"**Unblock career progression.** **{len(stuck)}** high-risk employees have waited "
            f"**{STAGNATION_YEARS}+ years** for a promotion "
            f"(most in {stuck['JobRole'].value_counts().idxmax()}).")
    if model is not None:
        b, a, avoided = impact(stuck, reset_promotion=True, raise_pct=promo_raise)
        text += (f" Promoting those who are ready (with a {promo_raise}% rise) lowers average "
                 f"risk **{b:.0%} → {a:.0%}** (≈ **{avoided.sum():.1f}** departures avoided).")
        text += roi_text("Promotion + rise", stuck,
                         float(annual_salary(stuck).sum() * promo_raise / 100), avoided)
    recs.append(text)

# 4) Equity ----------------------------------------------------------------- #
no_stock = high_risk[high_risk["StockOptionLevel"] == 0]
if len(no_stock):
    text = (f"**Use equity as a retention hook.** **{len(no_stock)}** high-risk employees hold "
            f"no stock options.")
    if model is not None:
        b, a, avoided = impact(no_stock, stock_level=1)
        text += f" A level-1 grant moves their average risk **{b:.0%} → {a:.0%}**."
        text += roi_text("Level-1 stock grant", no_stock,
                         float(len(no_stock) * stock_cost), avoided)
    recs.append(text)

# 5) Targeted retention programme at the cost-optimal cutoff ---------------- #
curve = wf.savings_curve(
    df["AttritionFlag"].to_numpy(), df["OOFRiskProb"].to_numpy(),
    annual_salary(df).to_numpy(), replacement_pct, programme_cost, success_rate)
best = curve.loc[curve["NetSavings"].idxmax()]
t_best = float(best["Threshold"])


def programme_value(group: pd.DataFrame) -> float:
    """Expected annual net value of enrolling `group` (active) in the programme."""
    gain = (group["ProjectedProbability"] * success_rate * annual_salary(group)
            * replacement_pct).sum()
    return float(gain - len(group) * programme_cost)


target_now = active[active["AttritionRiskProb"] >= t_best]
if len(active):
    proj_by_dept = active.groupby("Department")["ProjectedProbability"].mean().sort_values()
    focus = proj_by_dept.index[-1]
    focus_drv = dept_drivers[(dept_drivers["Department"] == focus)
                             & ~dept_drivers["Feature"].isin(wf.PROTECTED_FEATURES)]
    top_driver = (focus_drv.sort_values("Coefficient", ascending=False)["Label"].iloc[0]
                  if not focus_drv.empty else "overtime")
    disengaged = high_risk[high_risk["SatisfactionIndex"] < LOW_SATISFACTION]
    if best["NetSavings"] > 0:
        text = (f"**Run stay interviews for the {len(target_now)} active employees scoring ≥ "
                f"{t_best:.2f}**, the cost-optimal cutoff under your ROI assumptions. "
                f"Prioritise {focus} (projected attrition **{proj_by_dept.iloc[-1]:.1%}**, "
                f"strongest driver **{top_driver}**) and the **{len(disengaged)}** high-risk "
                f"employees scoring below {LOW_SATISFACTION} / 4 on satisfaction. Expected net "
                f"value ≈ **${programme_value(target_now):,.0f}/yr**.")
    else:
        text = (f"**Keep stay interviews narrow.** Under your ROI assumptions no score cutoff "
                f"makes a broad programme pay back; focus manager attention on {focus} "
                f"(projected attrition **{proj_by_dept.iloc[-1]:.1%}**, driver **{top_driver}**).")
    recs.append(text)

if recs:
    st.info("\n\n".join(f"{i}. {r}" for i, r in enumerate(recs, 1)), icon="💡")
else:
    st.info("Not enough data in the current selection to generate recommendations.")

# ---- Retention ROI summary ------------------------------------------------- #
if roi_rows:
    st.subheader("Retention ROI by Intervention")
    roi_df = pd.DataFrame(roi_rows).sort_values("Net Benefit", ascending=False)
    left, right = st.columns([3, 2])
    with left:
        st.dataframe(roi_df, hide_index=True, width="stretch", column_config={
            "Annual Cost": st.column_config.NumberColumn(format="dollar"),
            "Departures Avoided": st.column_config.NumberColumn(format="%.1f"),
            "Replacement Cost Avoided": st.column_config.NumberColumn(format="dollar"),
            "Net Benefit": st.column_config.NumberColumn(format="dollar"),
            "ROI": st.column_config.NumberColumn(format="%.1f×"),
        })
    with right:
        fig = go.Figure(go.Bar(
            x=roi_df["Net Benefit"], y=roi_df["Intervention"], orientation="h",
            marker_color=np.where(roi_df["Net Benefit"] >= 0, "#2E9E6B", "#D64545"),
            text=[f"${v:,.0f}" for v in roi_df["Net Benefit"]], textposition="auto"))
        fig.update_layout(title="Net annual benefit", xaxis_title="$", height=300,
                          yaxis=dict(autorange="reversed"), margin=dict(t=40, b=20))
        st.plotly_chart(fig, width="stretch")
    st.caption(
        f"Replacement cost = {replacement_pct:.0%} of annual salary; departures avoided come "
        "from the model's change in calibrated probability. Pay and promotion costs are also "
        "investments in fairness and market competitiveness, so a sub-1× ROI is not by itself "
        "a reason to skip them. Adjust assumptions in the sidebar.")

# ---- Cost-based targeting cutoff ------------------------------------------- #
st.subheader("Cost-Based Targeting Cutoff")
youden = metrics.get("youden_cutoff", 0.5)
fig = go.Figure(go.Scatter(x=curve["Threshold"], y=curve["NetSavings"], mode="lines",
                           line=dict(color="#3B6FB6", width=3), name="Net savings",
                           customdata=curve[["Targeted", "LeaversCaught"]],
                           hovertemplate="cutoff %{x:.2f}<br>net $%{y:,.0f}<br>targeted "
                                         "%{customdata[0]}<br>leavers caught "
                                         "%{customdata[1]}<extra></extra>"))
fig.add_hline(y=0, line_color="#7A8699")
fig.add_vline(x=t_best, line_dash="dash", line_color="#2E9E6B",
              annotation_text=f"Cost-optimal {t_best:.2f}", annotation_position="top left")
fig.add_vline(x=youden, line_dash="dot", line_color="#E8A33D",
              annotation_text=f"Youden {youden:.2f}", annotation_position="bottom right")
fig.add_vline(x=wf.HIGH_MIN, line_dash="dot", line_color="#D64545",
              annotation_text="High tier 0.70", annotation_position="top right")
fig.update_layout(title="Back-tested net savings of a retention programme by score cutoff",
                  xaxis_title="Risk score cutoff (target everyone at or above)",
                  yaxis_title="Net savings ($, past outcomes)", height=380, showlegend=False)
st.plotly_chart(fig, width="stretch")

high_tier_now = active[active["AttritionRiskProb"] > wf.HIGH_MIN]
k1, k2, k3, k4 = st.columns(4)
k1.metric("Optimal cutoff", f"{t_best:.2f}", border=True,
          help="Maximises (leavers caught × success rate × replacement cost) − programme "
               "cost on out-of-fold scores for past employees.")
k2.metric("To target now", f"{len(target_now):,}", border=True,
          help="Active employees at or above the cost-optimal cutoff.")
k3.metric("Net value / yr", fmt_money(programme_value(target_now)), border=True,
          help="Expected annual net value of the programme for those employees.")
k4.metric("High tier only", fmt_money(programme_value(high_tier_now)),
          delta=f"{len(high_tier_now)} employees", delta_color="off", border=True,
          help="Net value if only High-tier (> 70%) employees were targeted instead.")
st.caption("Unlike Youden's J, which weighs a missed leaver and a false alarm equally, this "
           "cutoff weighs them by their dollar cost, so it moves as you change the ROI "
           "assumptions.")

st.caption("Impact figures are simulated with the trained logistic regression and reflect "
           "statistical associations in historical data, not guaranteed causal effects.")
