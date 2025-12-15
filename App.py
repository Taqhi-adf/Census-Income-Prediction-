import streamlit as st
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns

st.set_page_config(page_title="Census Income Classification", layout="wide")
st.title("🧮 Census Income Classification Project")

# -----------------------------
# 1. Upload CSV
# -----------------------------
st.header("1️⃣ Upload Dataset")
uploaded_file = st.file_uploader("Upload your cleaned CSV file", type=["csv"])

if uploaded_file:
    df = pd.read_csv(uploaded_file)
    st.success("Dataset loaded successfully!")
    
    st.subheader("Dataset Preview")
    st.dataframe(df.head())

    # -----------------------------
    # 2. Feature Selection
    # -----------------------------
    st.header("2️⃣ Feature Selection")
    if 'income' not in df.columns:
        st.error("❌ Dataset must contain the 'income' column.")
    else:
        X = df.drop(columns=['income'])
        y = df['income']

        st.write("Features (X):")
        st.dataframe(X.head())
        st.write("Target (y):")
        st.dataframe(y.head())

        # -----------------------------
        # 3. Train-Test Split
        # -----------------------------
        st.header("3️⃣ Train-Test Split")
        test_size = st.slider("Test Size (%)", 10, 50, 20) / 100
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=42
        )
        st.write(f"Training samples: {X_train.shape[0]}")
        st.write(f"Testing samples: {X_test.shape[0]}")

        # -----------------------------
        # 4. Train Models
        # -----------------------------
        st.header("4️⃣ Model Training & Evaluation")
        results = []

        def evaluate_model(name, model, X_train, X_test, y_train, y_test):
            model.fit(X_train, y_train)
            y_pred = model.predict(X_test)
            acc = accuracy_score(y_test, y_pred)
            report = classification_report(y_test, y_pred, output_dict=True)
            cm = confusion_matrix(y_test, y_pred)
            results.append({
                "Model": name,
                "Accuracy": acc,
                "Classification Report": report,
                "Confusion Matrix": cm
            })
            return y_pred, acc, report, cm

        # Logistic Regression
        lr = LogisticRegression(max_iter=1000)
        y_pred1, acc1, report1, cm1 = evaluate_model("Logistic Regression", lr, X_train, X_test, y_train, y_test)

        # Random Forest
        rf = RandomForestClassifier()
        y_pred2, acc2, report2, cm2 = evaluate_model("Random Forest", rf, X_train, X_test, y_train, y_test)

        # Decision Tree
        dt = DecisionTreeClassifier()
        y_pred3, acc3, report3, cm3 = evaluate_model("Decision Tree", dt, X_train, X_test, y_train, y_test)

        # XGBoost
        xgb = XGBClassifier(n_estimators=200, max_depth=6, learning_rate=0.1, eval_metric='logloss', random_state=42)
        y_pred4, acc4, report4, cm4 = evaluate_model("XGBoost", xgb, X_train, X_test, y_train, y_test)

        # -----------------------------
        # 5. Display Results
        # -----------------------------
        st.header("5️⃣ Model Comparison")

        df_results = pd.DataFrame({
            "Model": ["Logistic Regression", "Random Forest", "Decision Tree", "XGBoost"],
            "Accuracy": [acc1, acc2, acc3, acc4]
        })
        st.dataframe(df_results)

        best_model = df_results.sort_values("Accuracy", ascending=False).iloc[0]
        st.success(f"🏆 Best Model: {best_model['Model']} with Accuracy = {best_model['Accuracy']:.3f}")

        # -----------------------------
        # 6. Confusion Matrix Visualization
        # -----------------------------
        st.header("6️⃣ Confusion Matrices")
        for res in results:
            st.subheader(res["Model"])
            cm_df = pd.DataFrame(res["Confusion Matrix"], index=["Actual 0", "Actual 1"], columns=["Pred 0", "Pred 1"])
            st.write(cm_df)
            fig, ax = plt.subplots()
            sns.heatmap(cm_df, annot=True, fmt='d', cmap='Blues', ax=ax)
            ax.set_title(f"{res['Model']} Confusion Matrix")
            st.pyplot(fig)

        # -----------------------------
        # 7. Optional: Classification Report
        # -----------------------------
        st.header("7️⃣ Classification Reports")
        for res in results:
            st.subheader(res["Model"])
            st.json(res["Classification Report"])

else:
    st.info("👆 Please upload the CSV file to start.")
