https://housepriceprediction-2901.streamlit.app/


# 🏠 House Price Classification

## 📌 Project Overview

This project predicts house price categories using Machine Learning Classification algorithms.

The project analyzes different house features such as square footage, number of bedrooms, bathrooms, year built, lot size, garage size, and neighborhood quality to classify houses into three price categories: Low, Medium, and High.

## 🎯 Project Objectives

- Perform Exploratory Data Analysis (EDA).
- Understand relationships between house features and prices.
- Preprocess numerical and categorical data.
- Convert house prices into three categories.
- Train multiple Classification models.
- Compare model performance.
- Select the best-performing model.
- Predict house price categories using a Streamlit application.

## 📂 Dataset Information

**Dataset Name:** house_price_regression_dataset.csv

### Features

| Feature | Description |
|---|---|
| Square_Footage | Total area of the house |
| Num_Bedrooms | Number of bedrooms |
| Num_Bathrooms | Number of bathrooms |
| Year_Built | Year the house was built |
| Lot_Size | Total land size |
| Garage_Size | Garage capacity |
| Neighborhood_Quality | Quality of the neighborhood |
| House_Price | Original house price |

## 🎯 Target Variable

The original `House_Price` column is converted into three categories using quantile-based classification.

- **Low** – Low price category
- **Medium** – Medium price category
- **High** – High price category

Target column: `Price_Category`

## 🛠️ Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- Streamlit
- Joblib

## ⚙️ Data Preprocessing

- Loaded and inspected the dataset.
- Checked missing values.
- Separated independent and dependent variables.
- Converted continuous house prices into Low, Medium, and High categories.
- Split the dataset into training and testing sets.
- Applied encoding and scaling where required.

## 🤖 Machine Learning Algorithms

The project compares the following Classification algorithms:

1. Logistic Regression
2. Decision Tree Classifier
3. Random Forest Classifier
4. Gradient Boosting Classifier
5. Extra Trees Classifier

The best-performing model is selected based on the F1 Score.

## 📊 Model Evaluation Metrics

- Accuracy Score
- Precision Score
- Recall Score
- F1 Score
- Confusion Matrix
- Classification Report

## 📈 Streamlit Application Features

- **Dashboard:** Dataset overview and important statistics.
- **EDA:** Visual analysis of house features and price categories.
- **Model Comparison:** Compare classification model performance.
- **Prediction:** Predict whether a house belongs to Low, Medium, or High price category.
- **Bulk Prediction:** Predict categories for multiple house records (if implemented).

## 📁 Project Structure

```text
House_Price_Prediction/
│
├── house_price_regression_dataset.csv
├── house.py
├── price-app.py
├── best_model.pkl
├── model_info.json
├── model_comparison.csv
├── requirements.txt
└── README.md

## 🎯 Output

The application predicts the house price category based on the given house features.

Possible predictions:

- Low
- Medium
- High

## 🔗 GitHub Repository

[House_Price_Prediction](https://github.com/jeevankhevalkar-collab/House_Price_Prediction)

## 👨‍💻 Author

**Jeevan Khevalkar**

BCA Graduate | Aspiring Data Analyst & Data Scientist
