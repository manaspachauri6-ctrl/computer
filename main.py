import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    confusion_matrix,
    ConfusionMatrixDisplay
)

# =====================================
# PAGE CONFIGURATION
# =====================================

st.set_page_config(
    page_title="Product Quality Inspection",
    page_icon="🏭",
    layout="wide"
)

st.title("🏭 Product Quality Inspection System")
st.subheader("Manufacturing Analysis and Prediction")

st.write(
    "Machine Learning based manufacturing inspection "
    "and predictive maintenance dashboard."
)

# =====================================
# DATASET URL
# =====================================

DATA_URL = (
    "https://raw.githubusercontent.com/"
    "jackquill/ai4i-predictive-maintenance/"
    "main/data/ai4i2020.csv"
)

# =====================================
# LOAD DATA
# =====================================

@st.cache_data
def load_data():

    data = pd.read_csv(DATA_URL)

    data.columns = data.columns.str.strip()

    return data


# =====================================
# TRAIN MODELS
# =====================================

@st.cache_resource
def trains_data(data):

    df = data.copy()

    # Required features
    features = [
        "Type",
        "Air temperature [K]",
        "Process temperature [K]",
        "Rotational speed [rpm]",
        "Torque [Nm]"
    ]

    # Add tool wear for failure classification
    classification_features = features + [
        "Tool wear [min]"
    ]

    # Clean data
    df = df.drop_duplicates()

    df = df.dropna(
        subset=classification_features + ["Machine failure"]
    )

    # ---------------------------------
    # REGRESSION MODEL
    # Predict Tool Wear
    # ---------------------------------

    X_reg = pd.get_dummies(
        df[features],
        columns=["Type"],
        dtype=int
    )

    y_reg = df["Tool wear [min]"]

    X_train_reg, X_test_reg, y_train_reg, y_test_reg = (
        train_test_split(
            X_reg,
            y_reg,
            test_size=0.20,
            random_state=42
        )
    )

    reg_model = RandomForestRegressor(
        n_estimators=150,
        max_depth=15,
        random_state=42,
        n_jobs=-1
    )

    reg_model.fit(X_train_reg, y_train_reg)

    y_pred_reg = reg_model.predict(X_test_reg)

    # Regression error metrics
    mae = mean_absolute_error(
        y_test_reg, y_pred_reg
    )

    mse = mean_squared_error(
        y_test_reg, y_pred_reg
    )

    rmse = np.sqrt(mse)

    r2 = r2_score(
        y_test_reg, y_pred_reg
    )

    # ---------------------------------
    # CLASSIFICATION MODEL
    # Predict Machine Failure
    # ---------------------------------

    X_clf = pd.get_dummies(
        df[classification_features],
        columns=["Type"],
        dtype=int
    )

    y_clf = df["Machine failure"].astype(int)

    X_train_clf, X_test_clf, y_train_clf, y_test_clf = (
        train_test_split(
            X_clf,
            y_clf,
            test_size=0.20,
            random_state=42,
            stratify=y_clf
        )
    )

    clf_model = RandomForestClassifier(
        n_estimators=200,
        max_depth=15,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1
    )

    clf_model.fit(X_train_clf, y_train_clf)

    y_pred_clf = clf_model.predict(X_test_clf)

    accuracy = accuracy_score(
        y_test_clf, y_pred_clf
    )

    precision = precision_score(
        y_test_clf,
        y_pred_clf,
        zero_division=0
    )

    recall = recall_score(
        y_test_clf,
        y_pred_clf,
        zero_division=0
    )

    f1 = f1_score(
        y_test_clf,
        y_pred_clf,
        zero_division=0
    )

    return (
        df,
        reg_model,
        clf_model,
        X_reg.columns.tolist(),
        X_clf.columns.tolist(),
        X_test_reg,
        y_test_reg,
        y_pred_reg,
        X_test_clf,
        y_test_clf,
        y_pred_clf,
        mae,
        mse,
        rmse,
        r2,
        accuracy,
        precision,
        recall,
        f1
    )


# =====================================
# LOAD AND TRAIN
# =====================================

try:

    with st.spinner("Loading data and training models..."):

        data = load_data()

        (
            clean_data,
            reg_model,
            clf_model,
            reg_columns,
            clf_columns,
            X_test_reg,
            y_test_reg,
            y_pred_reg,
            X_test_clf,
            y_test_clf,
            y_pred_clf,
            mae,
            mse,
            rmse,
            r2,
            accuracy,
            precision,
            recall,
            f1
        ) = trains_data(data)

except Exception as e:

    st.error(f"Error: {e}")
    st.stop()


# =====================================
# SIDEBAR
# =====================================

st.sidebar.title("🏭 Project Details")

st.sidebar.write("Project: Product Quality Inspection")

st.sidebar.write("Dataset: AI4I 2020")

st.sidebar.write("Regression: Random Forest")

st.sidebar.write("Classification: Random Forest")

st.sidebar.write("Framework: Streamlit")


# =====================================
# DATASET OVERVIEW
# =====================================

st.header("📁 Dataset Overview")

c1, c2, c3, c4 = st.columns(4)

with c1:
    st.metric("Total Records", len(clean_data))

with c2:
    st.metric(
        "Normal Records",
        int((clean_data["Machine failure"] == 0).sum())
    )

with c3:
    st.metric(
        "Failure Records",
        int((clean_data["Machine failure"] == 1).sum())
    )

with c4:
    st.metric(
        "Average Tool Wear",
        f"{clean_data['Tool wear [min]'].mean():.2f} min"
    )


# =====================================
# DATASET PREVIEW
# =====================================

with st.expander("View Dataset"):

    st.dataframe(
        clean_data.head(20),
        use_container_width=True
    )


# =====================================
# REGRESSION MODEL PERFORMANCE
# =====================================

st.header("📊 Regression Model Performance")

st.caption("Target variable: Tool wear [min]")

c1, c2, c3, c4 = st.columns(4)

with c1:
    st.metric("MAE", f"{mae:.2f}")

with c2:
    st.metric("MSE", f"{mse:.2f}")

with c3:
    st.metric("RMSE", f"{rmse:.2f}")

with c4:
    st.metric("R² Score", f"{r2:.3f}")


# =====================================
# CLASSIFICATION PERFORMANCE
# =====================================

st.header("🤖 Machine Failure Model Performance")

c1, c2, c3, c4 = st.columns(4)

with c1:
    st.metric("Accuracy", f"{accuracy * 100:.2f}%")

with c2:
    st.metric("Precision", f"{precision * 100:.2f}%")

with c3:
    st.metric("Recall", f"{recall * 100:.2f}%")

with c4:
    st.metric("F1 Score", f"{f1 * 100:.2f}%")


# =====================================
# ACTUAL VS PREDICTED GRAPH
# =====================================

st.header("📈 Actual vs Predicted Tool Wear")

fig1, ax1 = plt.subplots(figsize=(8, 5))

ax1.scatter(
    y_test_reg,
    y_pred_reg,
    alpha=0.5
)

min_val = min(y_test_reg.min(), y_pred_reg.min())
max_val = max(y_test_reg.max(), y_pred_reg.max())

ax1.plot(
    [min_val, max_val],
    [min_val, max_val],
    linestyle="--"
)

ax1.set_xlabel("Actual Tool Wear")
ax1.set_ylabel("Predicted Tool Wear")
ax1.set_title("Actual vs Predicted Values")

st.pyplot(fig1)

plt.close(fig1)


# =====================================
# ERROR DISTRIBUTION
# =====================================

st.header("📉 Prediction Error Distribution")

errors = np.array(y_test_reg) - y_pred_reg

fig2, ax2 = plt.subplots(figsize=(8, 4))

ax2.hist(
    errors,
    bins=30,
    edgecolor="black"
)

ax2.axvline(
    0,
    linestyle="--"
)

ax2.set_xlabel("Prediction Error")
ax2.set_ylabel("Frequency")
ax2.set_title("Distribution of Prediction Errors")

st.pyplot(fig2)

plt.close(fig2)


# =====================================
# RESIDUAL PLOT
# =====================================

st.header("📊 Residual Error Graph")

fig3, ax3 = plt.subplots(figsize=(8, 4))

ax3.scatter(
    y_pred_reg,
    errors,
    alpha=0.5
)

ax3.axhline(
    0,
    linestyle="--"
)

ax3.set_xlabel("Predicted Tool Wear")
ax3.set_ylabel("Residual Error")
ax3.set_title("Residuals vs Predicted Values")

st.pyplot(fig3)

plt.close(fig3)


# =====================================
# CONFUSION MATRIX
# =====================================

st.header("🔍 Confusion Matrix")

fig4, ax4 = plt.subplots(figsize=(6, 4))

cm = confusion_matrix(
    y_test_clf,
    y_pred_clf
)

disp = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=["Normal", "Failure"]
)

disp.plot(
    ax=ax4,
    cmap="Blues",
    colorbar=False
)

st.pyplot(fig4)

plt.close(fig4)


# =====================================
# FEATURE IMPORTANCE
# =====================================

st.header("⭐ Feature Importance")

importance = pd.DataFrame({

    "Feature": clf_columns,

    "Importance": clf_model.feature_importances_

}).sort_values(
    by="Importance",
    ascending=False
)

fig5, ax5 = plt.subplots(figsize=(9, 5))

ax5.barh(
    importance["Feature"],
    importance["Importance"]
)

ax5.set_xlabel("Importance")
ax5.set_title("Machine Failure Feature Importance")

ax5.invert_yaxis()

st.pyplot(fig5)

plt.close(fig5)


# =====================================
# FAILURE DISTRIBUTION
# =====================================

st.header("📊 Machine Failure Distribution")

failure_counts = clean_data[
    "Machine failure"
].value_counts().sort_index()

fig6, ax6 = plt.subplots(figsize=(7, 4))

ax6.bar(
    ["Normal", "Failure"],
    [
        failure_counts.get(0, 0),
        failure_counts.get(1, 0)
    ]
)

ax6.set_ylabel("Number of Records")

ax6.set_title("Normal vs Failure Records")

st.pyplot(fig6)

plt.close(fig6)


# =====================================
# USER INPUT PREDICTION
# =====================================

st.header("🧪 Product Inspection & Prediction")

st.write(
    "Enter machine parameters to predict tool wear "
    "and possible machine failure."
)

with st.form("prediction_form"):

    col1, col2 = st.columns(2)

    with col1:

        product_type = st.selectbox(
            "Product Type",
            ["L", "M", "H"]
        )

        air_temp = st.number_input(
            "Air Temperature (K)",
            min_value=295.0,
            max_value=305.0,
            value=300.0,
            step=0.1
        )

        process_temp = st.number_input(
            "Process Temperature (K)",
            min_value=305.0,
            max_value=315.0,
            value=310.0,
            step=0.1
        )

    with col2:

        speed = st.number_input(
            "Rotational Speed (rpm)",
            min_value=1000,
            max_value=3000,
            value=1500
        )

        torque = st.number_input(
            "Torque (Nm)",
            min_value=1.0,
            max_value=80.0,
            value=40.0,
            step=0.1
        )

        tool_wear = st.number_input(
            "Current Tool Wear (min)",
            min_value=0,
            max_value=260,
            value=100
        )

    submit = st.form_submit_button(
        "🔍 Inspect Product",
        use_container_width=True
    )


# =====================================
# MAKE PREDICTION
# =====================================

if submit:

    input_data = pd.DataFrame({

        "Type": [product_type],

        "Air temperature [K]": [air_temp],

        "Process temperature [K]": [process_temp],

        "Rotational speed [rpm]": [speed],

        "Torque [Nm]": [torque],

        "Tool wear [min]": [tool_wear]

    })

    # Regression input
    reg_input = input_data[
        ["Type"] +
        [
            "Air temperature [K]",
            "Process temperature [K]",
            "Rotational speed [rpm]",
            "Torque [Nm]"
        ]
    ]

    reg_input = pd.get_dummies(
        reg_input,
        columns=["Type"],
        dtype=int
    )

    reg_input = reg_input.reindex(
        columns=reg_columns,
        fill_value=0
    )

    # Classification input
    clf_input = pd.get_dummies(
        input_data,
        columns=["Type"],
        dtype=int
    )

    clf_input = clf_input.reindex(
        columns=clf_columns,
        fill_value=0
    )

    # Predictions
    predicted_wear = reg_model.predict(reg_input)[0]

    failure_prediction = clf_model.predict(clf_input)[0]

    probabilities = clf_model.predict_proba(clf_input)[0]

    failure_probability = probabilities[
        list(clf_model.classes_).index(1)
    ]

    normal_probability = 1 - failure_probability

    # Display results
    st.divider()

    st.subheader("📋 Prediction Results")

    p1, p2, p3 = st.columns(3)

    with p1:
        st.metric(
            "Predicted Tool Wear",
            f"{predicted_wear:.2f} min"
        )

    with p2:
        st.metric(
            "Normal Probability",
            f"{normal_probability * 100:.2f}%"
        )

    with p3:
        st.metric(
            "Failure Probability",
            f"{failure_probability * 100:.2f}%"
        )

    st.subheader("Inspection Status")

    if failure_prediction == 0:

        st.success(
            "✅ PASS - No machine failure predicted"
        )

        st.write(
            "The model predicts normal machine operation "
            "for these input parameters."
        )

    else:

        st.error(
            "⚠️ FAIL - Possible machine failure predicted"
        )

        st.write(
            "The model predicts possible machine failure. "
            "Further technical inspection is recommended."
        )

    st.progress(float(failure_probability))

    st.caption(
        "This is a machine failure prediction, not a "
        "certification of finished-product quality."
    )


# =====================================
# FOOTER
# =====================================

st.divider()

st.caption(
    "Product Quality Inspection System | "
    "Python | Scikit-learn | Streamlit"
)
