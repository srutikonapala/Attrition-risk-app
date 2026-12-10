import pandas as pd
import streamlit as st
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

st.set_page_config(page_title="Employee Attrition Risk", layout="wide")

DATA_FILE = "employee_risk_scores.xlsx"
DROP_COLS = ["EmployeeID", "Attrition", "RiskScore", "RiskBand"]


@st.cache_data
def load_data():
    return pd.read_excel(DATA_FILE, sheet_name="RiskScores")


@st.cache_resource
def train_model(df):
    X = df.drop(columns=DROP_COLS)
    y = df["Attrition"]
    cat = [c for c in X.columns if X[c].dtype == "object" or str(X[c].dtype) == "str"]
    num = [c for c in X.columns if c not in cat]
    pre = ColumnTransformer([
        ("cat", OneHotEncoder(handle_unknown="ignore"), cat),
        ("num", StandardScaler(), num),
    ])
    model = Pipeline([
        ("pre", pre),
        ("clf", LogisticRegression(max_iter=2000, class_weight="balanced")),
    ])
    model.fit(X, y)
    return model


def band(score):
    if score <= 30:
        return "Low"
    if score <= 60:
        return "Medium"
    return "High"


df = load_data()
model = train_model(df)
features = df.drop(columns=DROP_COLS)

st.title("Employee Attrition Prediction and Risk Scoring System")
tab1, tab2 = st.tabs(["Predict one employee", "Company dashboard"])

# ---------------- TAB 1: single employee prediction ----------------
with tab1:
    st.write("Enter the employee's details. Other fields use the typical (median/most common) value.")
    left, right = st.columns(2)

    row = {}
    for col in features.columns:  # start from typical values
        if features[col].dtype == "object" or str(features[col].dtype) == "str":
            row[col] = features[col].mode()[0]
        else:
            row[col] = float(features[col].median())

    with left:
        row["Age"] = st.slider("Age", 18, 60, 35)
        row["Department"] = st.selectbox("Department", sorted(features["Department"].unique()))
        row["JobRole"] = st.selectbox("Job role", sorted(features["JobRole"].unique()))
        row["MonthlyIncome"] = st.number_input("Monthly income", 1000, 20000, 5000, step=500)
        row["OverTime"] = st.selectbox("Works overtime?", ["No", "Yes"])
        row["BusinessTravel"] = st.selectbox("Business travel", sorted(features["BusinessTravel"].unique()))
    with right:
        row["YearsAtCompany"] = st.slider("Years at company", 0, 40, 5)
        row["TotalWorkingYears"] = st.slider("Total working years", 0, 40, 8)
        row["YearsSinceLastPromotion"] = st.slider("Years since last promotion", 0, 15, 1)
        row["DistanceFromHome"] = st.slider("Distance from home (km)", 1, 30, 9)
        row["JobSatisfaction"] = st.slider("Job satisfaction (1-4)", 1, 4, 3)
        row["WorkLifeBalance"] = st.slider("Work-life balance (1-4)", 1, 4, 3)
        row["MaritalStatus"] = st.selectbox("Marital status", sorted(features["MaritalStatus"].unique()))

    if st.button("Calculate risk", type="primary"):
        X_new = pd.DataFrame([row])[features.columns]
        score = model.predict_proba(X_new)[0, 1] * 100
        b = band(score)
        c1, c2 = st.columns(2)
        c1.metric("Attrition risk score", f"{score:.1f} / 100")
        c2.metric("Risk band", b)
        st.progress(min(int(score), 100))
        if b == "High":
            st.error("High risk: consider a retention conversation, a pay review, or reducing overtime.")
        elif b == "Medium":
            st.warning("Medium risk: monitor and check in on engagement.")
        else:
            st.success("Low risk.")

# ---------------- TAB 2: dashboard ----------------
with tab2:
    k1, k2, k3 = st.columns(3)
    k1.metric("Employees", f"{len(df):,}")
    k2.metric("Attrition rate", f"{df['Attrition'].mean() * 100:.1f}%")
    k3.metric("High-risk employees", int((df["RiskBand"] == "High").sum()))

    a, b_ = st.columns(2)
    with a:
        st.subheader("Employees by risk band")
        st.bar_chart(df["RiskBand"].value_counts().reindex(["Low", "Medium", "High"]))
    with b_:
        st.subheader("Attrition rate by department (%)")
        st.bar_chart(df.groupby("Department")["Attrition"].mean() * 100)

    a, b_ = st.columns(2)
    with a:
        st.subheader("Attrition rate by overtime (%)")
        st.bar_chart(df.groupby("OverTime")["Attrition"].mean() * 100)
    with b_:
        st.subheader("Attrition rate by job role (%)")
        st.bar_chart(df.groupby("JobRole")["Attrition"].mean() * 100)

    st.subheader("Top high-risk employees")
    cols = ["EmployeeID", "Department", "JobRole", "Age", "MonthlyIncome", "OverTime", "YearsAtCompany", "RiskScore", "RiskBand"]
    st.dataframe(df[df["RiskBand"] == "High"].sort_values("RiskScore", ascending=False)[cols].head(50), use_container_width=True)
