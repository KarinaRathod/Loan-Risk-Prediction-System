import streamlit as st
import pandas as pd
import numpy as np
import os
import pickle
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, roc_curve, auc

# ---------------- PAGE CONFIG ----------------
st.set_page_config(
    page_title="Loan Risk Prediction System",
    page_icon="💳",
    layout="wide"
)

st.title("💳 Loan Risk Prediction System")
st.markdown("### AI-Powered Loan Default Risk Assessment")

MODEL_FILE = "loan_model.pkl"

# ---------------- LOAD DATA ----------------
@st.cache_data
def load_data():
    try:
        df = pd.read_csv("loan_risk_prediction_dataset.csv")
        return df
    except Exception as e:
        st.error("Dataset not found. Please ensure 'loan_risk_prediction_dataset.csv' exists.")
        st.stop()

df = load_data()
df = df.dropna()

# ---------------- AUTO TARGET DETECTION ----------------
possible_targets = [
    "Loan_Status", "Risk", "Default",
    "Loan_Default", "Approved", "Status",
    "loan_status", "default", "risk"
]

TARGET_COLUMN = None

for col in possible_targets:
    if col in df.columns:
        TARGET_COLUMN = col
        break

# Fallback → last column
if TARGET_COLUMN is None:
    TARGET_COLUMN = df.columns[-1]
    st.warning(f"No common target name found. Using last column as target: {TARGET_COLUMN}")

st.sidebar.success(f"Target Column: {TARGET_COLUMN}")

X = df.drop(TARGET_COLUMN, axis=1)
y = df[TARGET_COLUMN]

# Convert categorical target to numeric
if y.dtype == "object":
    y = y.astype("category").cat.codes

# ---------------- FEATURE TYPES ----------------
categorical_cols = X.select_dtypes(include="object").columns.tolist()
numeric_cols = X.select_dtypes(exclude="object").columns.tolist()

# ---------------- PREPROCESSING ----------------
numeric_transformer = StandardScaler()
categorical_transformer = OneHotEncoder(handle_unknown="ignore")

preprocessor = ColumnTransformer(
    transformers=[
        ("num", numeric_transformer, numeric_cols),
        ("cat", categorical_transformer, categorical_cols),
    ]
)

model = RandomForestClassifier(
    n_estimators=300,
    max_depth=10,
    random_state=42
)

pipeline = Pipeline(steps=[
    ("preprocessor", preprocessor),
    ("model", model)
])

# ---------------- TRAIN / LOAD MODEL ----------------
if os.path.exists(MODEL_FILE):
    with open(MODEL_FILE, "rb") as f:
        pipeline = pickle.load(f)
else:
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    pipeline.fit(X_train, y_train)

    with open(MODEL_FILE, "wb") as f:
        pickle.dump(pipeline, f)

# ---------------- EVALUATION ----------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

pipeline.fit(X_train, y_train)
y_pred = pipeline.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)

st.sidebar.metric("Model Accuracy", f"{round(accuracy*100,2)}%")

# ---------------- USER INPUT ----------------
st.subheader("📋 Applicant Information")

input_data = {}
col1, col2 = st.columns(2)

for i, col in enumerate(X.columns):
    if col in categorical_cols:
        options = df[col].unique()
        if i % 2 == 0:
            input_data[col] = col1.selectbox(col, options)
        else:
            input_data[col] = col2.selectbox(col, options)
    else:
        mean_val = float(df[col].mean())
        if i % 2 == 0:
            input_data[col] = col1.number_input(col, value=mean_val)
        else:
            input_data[col] = col2.number_input(col, value=mean_val)

# ---------------- PREDICTION ----------------
if st.button("🔍 Predict Loan Risk"):

    input_df = pd.DataFrame([input_data])
    prediction = pipeline.predict(input_df)[0]
    probability = pipeline.predict_proba(input_df)[0][1]

    st.subheader("📊 Prediction Result")

    if prediction == 1:
        st.error(f"⚠️ High Risk Applicant")
        st.write(f"Risk Probability: {round(probability*100,2)}%")
    else:
        st.success("✅ Low Risk Applicant")
        st.write(f"Confidence Score: {round((1-probability)*100,2)}%")

# ---------------- CONFUSION MATRIX ----------------
st.subheader("📈 Confusion Matrix")

cm = confusion_matrix(y_test, y_pred)

fig1, ax1 = plt.subplots()
ax1.matshow(cm)
for (i, j), val in np.ndenumerate(cm):
    ax1.text(j, i, f'{val}', ha='center', va='center')
plt.xlabel("Predicted")
plt.ylabel("Actual")
st.pyplot(fig1)

# ---------------- ROC CURVE ----------------
st.subheader("📉 ROC Curve")

y_prob = pipeline.predict_proba(X_test)[:,1]
fpr, tpr, _ = roc_curve(y_test, y_prob)
roc_auc = auc(fpr, tpr)

fig2, ax2 = plt.subplots()
ax2.plot(fpr, tpr, label=f"AUC = {roc_auc:.2f}")
ax2.plot([0,1],[0,1],'--')
ax2.set_xlabel("False Positive Rate")
ax2.set_ylabel("True Positive Rate")
ax2.legend()
st.pyplot(fig2)

# ---------------- FEATURE IMPORTANCE ----------------
st.subheader("🔥 Top 10 Feature Importance")

feature_names = pipeline.named_steps["preprocessor"].get_feature_names_out()
importances = pipeline.named_steps["model"].feature_importances_

importance_df = pd.DataFrame({
    "Feature": feature_names,
    "Importance": importances
}).sort_values(by="Importance", ascending=False).head(10)

st.bar_chart(importance_df.set_index("Feature"))

# ---------------- DATA PREVIEW ----------------
st.subheader("📄 Dataset Preview")
st.dataframe(df.head())