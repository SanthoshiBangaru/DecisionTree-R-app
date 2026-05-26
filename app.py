import warnings
warnings.filterwarnings("ignore")

import os
import streamlit as st
import pandas as pd
import plotly.express as px

from sklearn.datasets import fetch_california_housing

from sklearn.model_selection import (
    train_test_split,
    GridSearchCV
)

from sklearn.preprocessing import StandardScaler

from sklearn.tree import DecisionTreeRegressor

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

# =========================================================
# PAGE CONFIGURATION
# =========================================================

st.set_page_config(
    page_title="Decision Tree Regressor",
    page_icon="🌳",
    layout="wide"
)

# =========================================================
# TITLE
# =========================================================

st.title("🌳 Decision Tree Regressor Dashboard")

def load_css(css_file):
    with open(css_file) as f:
        st.markdown(
            f"<style>{f.read()}</style>",
            unsafe_allow_html=True
        )

load_css("style.css")

st.markdown("""
This application demonstrates Decision Tree Regression
with hyperparameter tuning and preprocessing.

### Features Included
- Dataset Loading
- Data Cleaning
- Data Preprocessing
- Hyperparameter Tuning
- Model Training
- Prediction
- Model Evaluation
- Feature Importance
- Save Preprocessed Dataset
""")

# =========================================================
# LOAD DATASET
# =========================================================

st.header("📂 Step 1 : Load Dataset")

housing = fetch_california_housing()

X = pd.DataFrame(
    housing.data,
    columns=housing.feature_names
)

y = pd.Series(
    housing.target,
    name="Price"
)

df = pd.concat([X, y], axis=1)

# =========================================================
# DATASET PREVIEW
# =========================================================

st.subheader("Dataset Preview")

st.dataframe(
    df.head(),
    use_container_width=True
)

# =========================================================
# DATASET METRICS
# =========================================================

col1, col2, col3 = st.columns(3)

with col1:
    st.metric("Rows", df.shape[0])

with col2:
    st.metric("Columns", df.shape[1])

with col3:
    st.metric("Features", X.shape[1])

# =========================================================
# DATA CLEANING
# =========================================================

st.header("🧹 Step 2 : Data Cleaning")

col1, col2 = st.columns(2)

with col1:

    st.subheader("Missing Values")

    st.dataframe(df.isnull().sum())

with col2:

    st.subheader("Duplicate Rows")

    duplicates = df.duplicated().sum()

    st.write(f"Duplicate Rows : {duplicates}")

# Remove duplicates

df.drop_duplicates(inplace=True)

st.success("✅ Data Cleaning Completed")

# =========================================================
# PREPROCESSING
# =========================================================

st.header("⚙️ Step 3 : Data Preprocessing")

X = df.drop("Price", axis=1)
y = df["Price"]

# =========================================================
# FEATURE SCALING
# =========================================================

scaler = StandardScaler()

X_scaled = scaler.fit_transform(X)

X_scaled_df = pd.DataFrame(
    X_scaled,
    columns=X.columns
)

st.success("✅ Feature Scaling Applied")

# =========================================================
# SAVE PREPROCESSED DATA
# =========================================================

st.subheader("💾 Save Preprocessed Dataset")

os.makedirs("data", exist_ok=True)

processed_df = X_scaled_df.copy()

processed_df["Price"] = y.values

if st.button("Save Preprocessed Data"):

    processed_df.to_csv(
        "data/preprocessed_california_housing.csv",
        index=False
    )

    st.success(
        "✅ Preprocessed dataset saved successfully in data/ folder"
    )

# =========================================================
# TRAIN TEST SPLIT
# =========================================================

st.header("✂️ Step 4 : Train Test Split")

X_train, X_test, y_train, y_test = train_test_split(
    X_scaled,
    y,
    test_size=0.2,
    random_state=42
)

col1, col2 = st.columns(2)

with col1:
    st.metric("Training Samples", X_train.shape[0])

with col2:
    st.metric("Testing Samples", X_test.shape[0])

# =========================================================
# HYPERPARAMETER TUNING
# =========================================================

st.header("🎛️ Step 5 : Hyperparameter Tuning")

params = {
    "max_depth": [3, 5, 10, None],
    "min_samples_split": [2, 5, 10],
    "min_samples_leaf": [1, 2, 4]
}

grid = GridSearchCV(
    DecisionTreeRegressor(random_state=42),
    params,
    cv=5,
    scoring="r2",
    n_jobs=-1
)

grid.fit(X_train, y_train)

model = grid.best_estimator_

st.success("✅ Hyperparameter Tuning Completed")

# =========================================================
# BEST PARAMETERS
# =========================================================

col1, col2, col3 = st.columns(3)

with col1:
    st.metric(
        "Best Depth",
        str(grid.best_params_["max_depth"])
    )

with col2:
    st.metric(
        "Min Split",
        grid.best_params_["min_samples_split"]
    )

with col3:
    st.metric(
        "CV R² Score",
        round(grid.best_score_, 4)
    )

# =========================================================
# MODEL TRAINING
# =========================================================

st.header("🤖 Step 6 : Model Training")

model.fit(X_train, y_train)

st.success("✅ Decision Tree Regressor Trained Successfully")

# =========================================================
# PREDICTIONS
# =========================================================

st.header("📌 Step 7 : Predictions")

y_pred = model.predict(X_test)

prediction_df = pd.DataFrame({
    "Actual Price": y_test.values,
    "Predicted Price": y_pred
})

st.dataframe(
    prediction_df.head(10),
    use_container_width=True
)

# =========================================================
# MODEL EVALUATION
# =========================================================

st.header("📉 Step 8 : Model Evaluation")

mae = mean_absolute_error(y_test, y_pred)

mse = mean_squared_error(y_test, y_pred)

rmse = mse ** 0.5

r2 = r2_score(y_test, y_pred)

col1, col2 = st.columns(2)

with col1:
    st.metric("MAE", round(mae, 4))

with col2:
    st.metric("RMSE", round(rmse, 4))

col3, col4 = st.columns(2)

with col3:
    st.metric("MSE", round(mse, 4))

with col4:
    st.metric("R² Score", round(r2, 4))

# =========================================================
# ACTUAL VS PREDICTED GRAPH
# =========================================================

st.subheader("Actual vs Predicted")

plot_df = pd.DataFrame({
    "Actual": y_test.values,
    "Predicted": y_pred
})

fig1 = px.scatter(
    plot_df,
    x="Actual",
    y="Predicted",
    title="Actual vs Predicted Prices"
)

st.plotly_chart(
    fig1,
    use_container_width=True
)

# =========================================================
# FEATURE IMPORTANCE
# =========================================================

st.header("📊 Step 9 : Feature Importance")

importance = pd.DataFrame({
    "Feature": X.columns,
    "Importance": model.feature_importances_
})

importance = importance.sort_values(
    by="Importance",
    ascending=False
)

fig2 = px.bar(
    importance.head(10),
    x="Importance",
    y="Feature",
    orientation="h",
    title="Top 10 Important Features"
)

st.plotly_chart(
    fig2,
    use_container_width=True
)

# =========================================================
# USER INPUT PREDICTION
# =========================================================

st.header("🎯 Step 10 : Predict House Price")

user_input = []

col1, col2 = st.columns(2)

columns = list(X.columns)

for i in range(len(columns)):

    with col1 if i % 2 == 0 else col2:

        val = st.number_input(
            f"Enter {columns[i]}",
            value=float(df[columns[i]].mean())
        )

        user_input.append(val)

# =========================================================
# PREPARE INPUT
# =========================================================

scaled_input = scaler.transform([user_input])

prediction = model.predict(scaled_input)[0]

# =========================================================
# DISPLAY PREDICTION
# =========================================================

if st.button("Predict Price"):

    st.markdown(
        f"""
        <div style="
            background-color:#16a34a;
            padding:20px;
            border-radius:10px;
            text-align:center;
            color:white;
            font-size:24px;
        ">
            Predicted House Price : {prediction:.2f}
        </div>
        """,
        unsafe_allow_html=True
    )

# =========================================================
# INSIGHTS
# =========================================================

st.header("🧠 Insights")

st.write("""
- Decision Tree Regression captures nonlinear relationships.
- Hyperparameter tuning improves prediction performance.
- Feature importance identifies impactful housing attributes.
- Decision Trees are easy to interpret and visualize.
- Preprocessed data can be reused for future ML workflows.
""")