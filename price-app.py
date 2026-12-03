# app.py

import os
import json
import pickle
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns


# 1. PAGE CONFIG

st.set_page_config(
    page_title="House Price Classification", page_icon="🏠", layout="wide"
)

st.title("🏠 House Price Classification")
st.write("Predict house price categories using Machine Learning Classification Models.")


# 2. FILE PATHS


# 2. FILE PATHS

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

MODEL_PATH = os.path.join(
    BASE_DIR, "best_model.pkl"
)

INFO_PATH = os.path.join(
    BASE_DIR, "model_info.json"
)

DATA_PATH = os.path.join(
    BASE_DIR, "house_price_regression_dataset.csv"
)

COMPARISON_PATH = os.path.join(
    BASE_DIR, "model_comparison.csv"
)



# 3. FEATURE COLUMNS

FEATURES = [
    "Square_Footage",
    "Num_Bedrooms",
    "Num_Bathrooms",
    "Year_Built",
    "Lot_Size",
    "Garage_Size",
    "Neighborhood_Quality",
]


# 4. LOAD MODEL


@st.cache_resource
def load_model():

    with open(MODEL_PATH, "rb") as file:
        model = pickle.load(file)

    with open(INFO_PATH, "r") as file:
        info = json.load(file)

    return model, info


@st.cache_data
def load_dataset():

    df = pd.read_csv(DATA_PATH)

    # Same classification target creation as train_model.py
    df["Price_Category"] = pd.qcut(
        df["House_Price"].rank(method="first"), q=3, labels=["Low", "Medium", "High"]
    )

    return df


# Check Model Files

if not os.path.exists(MODEL_PATH):
    st.error("Model file not found! Please run train_model.py first.")
    st.stop()

if not os.path.exists(INFO_PATH):
    st.error("Model information file not found.")
    st.stop()


try:
    model, model_info = load_model()

except Exception as e:
    st.error(f"Unable to load model: {e}")
    st.stop()


# 5. SIDEBAR

st.sidebar.title("🏠 Navigation")

page = st.sidebar.radio(
    "Select Page",
    ["Dashboard", "EDA", "Model Comparison", "House Price Classification"],
)


# 6. DASHBOARD

if page == "Dashboard":
    st.header("Project Dashboard")

    st.write(
        "This application uses Classification algorithms "
        "to predict house price categories."
    )

    col1, col2, col3 = st.columns(3)

    col1.metric("Best Model", model_info["best_model"])

    col2.metric("Best F1 Score", f"{model_info['best_f1_score']:.4f}")

    col3.metric("Number of Classes", "3")

    st.divider()

    st.subheader("Dataset Features")

    feature_data = pd.DataFrame(
        {
            "Feature": FEATURES,
            "Description": [
                "Total house area",
                "Number of bedrooms",
                "Number of bathrooms",
                "Construction year",
                "Plot size",
                "Garage capacity",
                "Neighborhood quality score",
            ],
        }
    )

    st.dataframe(feature_data, use_container_width=True, hide_index=True)

    st.subheader("Classification Categories")

    c1, c2, c3 = st.columns(3)

    c1.metric("Low Price", "Low")
    c2.metric("Medium Price", "Medium")
    c3.metric("High Price", "High")

    st.info(
        "Go to House Price Classification to predict the price category of a house."
    )


# 7. EDA

elif page == "EDA":
    st.header("📊 Exploratory Data Analysis")

    if not os.path.exists(DATA_PATH):
        st.warning("Dataset file not found.")
        st.stop()

    df = load_dataset()

    st.subheader("Dataset Preview")

    st.dataframe(df.head(20), use_container_width=True)

    col1, col2, col3 = st.columns(3)

    col1.metric("Total Rows", f"{df.shape[0]:,}")
    col2.metric("Total Columns", df.shape[1])
    col3.metric("Missing Values", int(df.isnull().sum().sum()))

    st.subheader("Summary Statistics")

    st.dataframe(df.describe().round(2), use_container_width=True)

    st.subheader("Missing Values")

    missing = df.isnull().sum()

    fig, ax = plt.subplots(figsize=(9, 4))

    missing.plot(kind="bar", ax=ax)

    ax.set_ylabel("Missing Values")
    ax.set_title("Missing Values by Column")

    plt.xticks(rotation=35)
    plt.tight_layout()

    st.pyplot(fig)
    plt.close(fig)

    st.subheader("Price Category Distribution")

    fig, ax = plt.subplots(figsize=(9, 4))

    sns.countplot(data=df, x="Price_Category", order=["Low", "Medium", "High"], ax=ax)

    ax.set_title("House Price Category Distribution")

    st.pyplot(fig)
    plt.close(fig)

    st.subheader("Correlation Heatmap")

    fig, ax = plt.subplots(figsize=(10, 6))

    sns.heatmap(
        df.select_dtypes(include=np.number).corr(),
        annot=True,
        cmap="coolwarm",
        fmt=".2f",
        ax=ax,
    )

    st.pyplot(fig)
    plt.close(fig)

    st.subheader("Square Footage vs House Price")

    fig, ax = plt.subplots(figsize=(9, 5))

    sns.scatterplot(
        data=df,
        x="Square_Footage",
        y="House_Price",
        hue="Price_Category",
        hue_order=["Low", "Medium", "High"],
        ax=ax,
    )

    ax.set_title("Area vs House Price Category")

    st.pyplot(fig)
    plt.close(fig)


# 8. MODEL COMPARISON

elif page == "Model Comparison":
    st.header("📈 Classification Model Comparison")

    if not os.path.exists(COMPARISON_PATH):
        st.warning("Model comparison file not found. Run train_model.py first.")
        st.stop()

    results = pd.read_csv(COMPARISON_PATH)

    st.subheader("Model Evaluation Results")

    st.dataframe(results.round(4), use_container_width=True, hide_index=True)

    st.subheader("Accuracy Comparison")

    fig, ax = plt.subplots(figsize=(9, 4))

    sns.barplot(data=results, x="Model", y="Accuracy", ax=ax)

    plt.xticks(rotation=25)
    ax.set_title("Accuracy by Model")
    plt.tight_layout()

    st.pyplot(fig)
    plt.close(fig)

    st.subheader("F1 Score Comparison")

    fig, ax = plt.subplots(figsize=(9, 4))

    sns.barplot(data=results, x="Model", y="F1 Score", ax=ax)

    plt.xticks(rotation=25)
    ax.set_title("F1 Score by Model")
    plt.tight_layout()

    st.pyplot(fig)
    plt.close(fig)

    st.subheader("Precision and Recall Comparison")

    metric_data = results.melt(
        id_vars="Model",
        value_vars=["Precision", "Recall"],
        var_name="Metric",
        value_name="Score",
    )

    fig, ax = plt.subplots(figsize=(10, 5))

    sns.barplot(data=metric_data, x="Model", y="Score", hue="Metric", ax=ax)

    plt.xticks(rotation=25)
    ax.set_title("Precision and Recall by Model")
    plt.tight_layout()

    st.pyplot(fig)
    plt.close(fig)

    st.success(f"Selected Best Model: {model_info['best_model']}")


# 9. HOUSE PRICE CLASSIFICATION

elif page == "House Price Classification":
    st.header("🏡 Predict House Price Category")

    st.write("Enter the house details below.")

    with st.form("prediction_form"):
        col1, col2 = st.columns(2)

        with col1:
            square_footage = st.number_input(
                "Square Footage", min_value=1.0, value=2000.0, step=100.0
            )

            bedrooms = st.number_input(
                "Number of Bedrooms", min_value=0, max_value=20, value=3
            )

            bathrooms = st.number_input(
                "Number of Bathrooms", min_value=0, max_value=20, value=2
            )

            year_built = st.number_input(
                "Year Built", min_value=1800, max_value=2100, value=2000
            )

        with col2:
            lot_size = st.number_input("Lot Size", min_value=0.0, value=2.5, step=0.1)

            garage_size = st.number_input(
                "Garage Size", min_value=0, max_value=20, value=1
            )

            neighborhood_quality = st.slider(
                "Neighborhood Quality", min_value=1, max_value=10, value=5
            )

        submit = st.form_submit_button(
            "Predict Price Category", use_container_width=True
        )

    if submit:
        input_data = pd.DataFrame(
            [
                [
                    square_footage,
                    bedrooms,
                    bathrooms,
                    year_built,
                    lot_size,
                    garage_size,
                    neighborhood_quality,
                ]
            ],
            columns=FEATURES,
        )

        try:
            prediction = model.predict(input_data)[0]

            st.success("Prediction Completed!")

            if prediction == "Low":
                st.success("🏠 Low Price Category")

            elif prediction == "Medium":
                st.warning("🏠 Medium Price Category")

            elif prediction == "High":
                st.error("🏠 High Price Category")

            st.subheader("Input Details")

            st.dataframe(input_data, use_container_width=True, hide_index=True)

        except Exception as e:
            st.error(f"Prediction Error: {e}")


# 10. BATCH PREDICTION

st.sidebar.divider()

st.sidebar.subheader("Bulk Prediction")

batch_file = st.sidebar.file_uploader(
    "Upload houses CSV", type=["csv"], key="batch_upload"
)

if batch_file is not None:
    try:
        batch_data = pd.read_csv(batch_file)

        missing_features = [col for col in FEATURES if col not in batch_data.columns]

        if missing_features:
            st.sidebar.error("Missing columns: " + ", ".join(missing_features))

        else:
            batch_input = batch_data[FEATURES].apply(pd.to_numeric, errors="coerce")

            if batch_input.isnull().any().any():
                st.sidebar.error(
                    "Input features contain missing or non-numeric values."
                )

            else:
                batch_predictions = model.predict(batch_input)

                batch_data["Predicted_Price_Category"] = batch_predictions

                st.sidebar.success(f"{len(batch_data)} predictions completed!")

                st.sidebar.download_button(
                    "Download Predictions",
                    data=batch_data.to_csv(index=False).encode("utf-8"),
                    file_name="house_price_classification.csv",
                    mime="text/csv",
                )

    except Exception as e:
        st.sidebar.error(f"Bulk prediction error: {e}")


st.divider()

st.caption("House Price Classification | Machine Learning Project")
