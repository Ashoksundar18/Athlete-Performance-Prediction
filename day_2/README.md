# Athlete Performance Optimization Project

## Overview

This project provides a comprehensive Machine Learning solution for optimizing athlete performance. It covers the entire ML lifecycle, from data generation and preprocessing to model training, evaluation, and an interactive dashboard for insights. The goal is to enable personalized training strategies based on data-driven predictions.

## Project Structure

The project is organized into the following directories:

- `/data`: Contains the raw and processed datasets.
- `/src`: Contains all Python scripts for data generation, preprocessing, EDA, feature engineering, and modeling.
- `/models`: Stores the trained machine learning models.
- `/visualizations`: Contains generated plots and charts from EDA and feature importance analysis.
- `/dashboard`: Contains the HTML and JSON files for the interactive dashboard.
- `/documentation`: Contains the technical report and other relevant documentation.

## Phases of the Project

This project was executed in 10 distinct phases:

1.  **Project Setup, Synthetic Dataset Generation, and Environment Preparation:** Initial setup, creation of a synthetic athlete performance dataset, and installation of necessary libraries.
2.  **Dataset Analysis and Data Preprocessing Pipeline:** In-depth analysis of the dataset, including duplicate removal, missing value imputation, categorical encoding, and feature scaling.
3.  **Exploratory Data Analysis (EDA):** Visual exploration of data distributions, relationships, and potential outliers using various plots.
4.  **Feature Engineering:** Creation of new, more informative features from existing ones to improve model performance.
5.  **Model Selection:** Comparison of several machine learning models using cross-validation to identify the best-performing algorithm.
6.  **Model Training:** Training of the selected model (Random Forest Regressor) with hyperparameter tuning.
7.  **Model Evaluation:** Assessment of the trained model's performance on unseen data using key regression metrics.
8.  **Feature Importance:** Identification of the most influential features in predicting athlete performance.
9.  **Interactive HTML Dashboard (Power BI-style):** Development of a web-based dashboard to visualize key performance indicators and model insights.
10. **Technical Documentation and README:** Creation of a detailed technical report and this README file to document the project.

## How to Run the Project

To replicate the project, follow these steps:

1.  **Clone the repository:**
    ```bash
    git clone <repository_url>
    cd athlete-performance-optimization
    ```
2.  **Set up the environment:**
    ```bash
    sudo pip3 install pandas openpyxl scikit-learn matplotlib seaborn xgboost joblib
    ```
3.  **Generate Synthetic Data:**
    ```bash
    python3 src/generate_data.py
    ```
4.  **Run Data Analysis and Preprocessing:**
    ```bash
    python3 src/phase1_2_part1.py
    python3 src/phase1_2_part2_analysis.py
    python3 src/phase1_2_part3_preprocessing.py
    ```
5.  **Perform EDA:**
    ```bash
    python3 src/phase3_eda.py
    ```
6.  **Execute Feature Engineering:**
    ```bash
    python3 src/phase4_feature_engineering.py
    ```
7.  **Run Modeling (Selection, Training, Evaluation, Feature Importance):**
    ```bash
    python3 src/phase5_8_modeling.py
    ```
8.  **Generate Dashboard Data:**
    ```bash
    python3 src/dashboard_data.py
    ```
9.  **View Dashboard:** Open `/home/ubuntu/dashboard/index.html` in your web browser.

## Deliverables

-   `Athlete_Performance_Cleaned_Dataset.xlsx`: The synthetic dataset.
-   `X_train_processed.csv`, `X_test_processed.csv`, `y_train.csv`, `y_test.csv`, `y_train_cat.csv`, `y_test_cat.csv`: Processed data files.
-   `Athlete_Performance_with_Features.csv`: Dataset with engineered features.
-   `preprocessor.joblib`: Trained data preprocessor.
-   `best_model.joblib`: Trained machine learning model.
-   `/visualizations/*.png`: Various plots and charts from EDA and feature importance.
-   `/dashboard/index.html`: Interactive HTML dashboard.
-   `/dashboard/dashboard_data.json`: Data used by the dashboard.
-   `/documentation/Technical_Report.md`: Detailed technical report.
-   `README.md`: Project README file.

## Conclusion

This project successfully demonstrates a complete ML workflow for athlete performance optimization. The insights gained from this project can be used to develop more personalized and effective training programs, ultimately leading to improved athlete performance and reduced injury risk.
