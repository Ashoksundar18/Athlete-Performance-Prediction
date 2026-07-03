import streamlit as st
import pandas as pd
import numpy as np
import joblib
from pathlib import Path

# =========================================================
# PAGE CONFIGURATION
# =========================================================

st.set_page_config(
    page_title="Athlete Performance Prediction",
    page_icon="🏃",
    layout="wide"
)

# =========================================================
# PROJECT PATHS
# =========================================================



project_root = Path(__file__).resolve().parent.parent

data_path = project_root / "day_1" / "data" / "Athlete_Performance_Cleaned_Dataset.xlsx"
model_path = project_root / "day_1" / "models" / "best_model.joblib"

preprocessor_path = project_root / "day_1" / "models" / "preprocessor.joblib"


visualization_path = project_root / "day_1" / "visualizations"

# =========================================================
# LOAD DATASET
# =========================================================

try:
    df = pd.read_excel(data_path)
except:
    df = None

# =========================================================
# LOAD MODEL
# =========================================================

try:
    model = joblib.load(model_path)
    preprocessor = joblib.load(preprocessor_path)
except:
    model = None
    preprocessor = None

# =========================================================
# SIDEBAR
# =========================================================

st.sidebar.title("🏃 Navigation")

page = st.sidebar.radio(

    "Select Page",

    [

        "🏠 Home",

        "📊 Dataset",

        "📈 Visualizations",

        "🤖 Prediction",

        "📋 Model Performance",

        "ℹ About"

    ]

)

# =========================================================
# HOME PAGE
# =========================================================

if page == "🏠 Home":

    st.title("🏃 Personalized Sports Training")

    st.markdown("---")

    st.header("Machine Learning Project")

    st.success("Level 1 & Day 2 Completed Successfully")

    c1,c2,c3 = st.columns(3)

    c1.metric("Dataset","1000 Athletes")

    c2.metric("Algorithms","6")

    c3.metric("Best Model","Linear Regression")

    st.markdown("---")

    st.subheader("Algorithms Used")

    st.write("""

✅ Linear Regression

✅ Decision Tree

✅ Random Forest

✅ Gradient Boosting

✅ XGBoost

✅ LightGBM

""")

    st.subheader("Project Workflow")

    st.write("""

1️⃣ Data Cleaning

2️⃣ Exploratory Data Analysis

3️⃣ Data Preprocessing

4️⃣ Feature Engineering

5️⃣ Machine Learning

6️⃣ Hyperparameter Tuning

7️⃣ Model Evaluation

8️⃣ Streamlit Deployment

""")

# =========================================================
# DATASET PAGE
# =========================================================

if page == "📊 Dataset":

    st.title("📊 Dataset Overview")

    if df is None:

        st.error("Dataset Not Found")

    else:

        st.subheader("Dataset Shape")

        st.write(df.shape)

        st.subheader("First 10 Rows")

        st.dataframe(df.head(10),use_container_width=True)

        st.subheader("Columns")

        st.write(df.columns.tolist())

        st.subheader("Data Types")

        st.dataframe(df.dtypes.astype(str))

        st.subheader("Missing Values")

        st.dataframe(

            df.isnull().sum().rename("Missing Count")

        )

        st.subheader("Statistical Summary")

        st.dataframe(df.describe())
        # =========================================================
# VISUALIZATIONS PAGE
# =========================================================

if page == "📈 Visualizations":

    st.title("📈 Data Visualizations")

    image_files = [
        ("Histograms", "histograms.png"),
        ("Box Plots", "boxplots.png"),
        ("Correlation Heatmap", "correlation_heatmap.png"),
        ("Count Plots", "countplots.png"),
        ("Target vs Categories", "target_vs_categorical.png"),
        ("Feature Importance", "feature_importance.png")
    ]

    for title, filename in image_files:

        st.subheader(title)

        image_path = visualization_path / filename

        if image_path.exists():

            st.image(str(image_path), use_container_width=True)

        else:

            st.warning(f"{filename} not found.")

# =========================================================
# PREDICTION PAGE
# =========================================================

if page == "🤖 Prediction":

    st.title("🤖 Athlete Performance Prediction")

    st.write("Enter the athlete details below.")

    st.markdown("---")

    col1, col2 = st.columns(2)

    with col1:

        athlete_id = st.text_input(
            "Athlete ID",
            "ATH_0001"
        )

        gender = st.selectbox(
            "Gender",
            [
                "Male",
                "Female",
                "Other"
            ]
        )

        sport = st.selectbox(
            "Sport",
            [
                "Running",
                "Swimming",
                "Cycling",
                "Triathlon",
                "Weightlifting"
            ]
        )

        age = st.number_input(
            "Age",
            min_value=18,
            max_value=50,
            value=25
        )

        training_hours = st.slider(
            "Training Hours",
            5.0,
            25.0,
            15.0
        )

        sleep_hours = st.slider(
            "Sleep Hours",
            5.0,
            10.0,
            7.5
        )

    with col2:

        calories = st.number_input(
            "Calories Burned",
            min_value=1500,
            max_value=4500,
            value=3000
        )

        heart_rate = st.slider(
            "Heart Rate",
            50,
            80,
            65
        )

        recovery = st.slider(
            "Recovery Score",
            0.0,
            100.0,
            70.0
        )

        speed = st.slider(
            "Speed",
            5.0,
            30.0,
            15.0
        )

        distance = st.slider(
            "Distance",
            5.0,
            100.0,
            50.0
        )

        previous = st.slider(
            "Previous Performance",
            40.0,
            95.0,
            70.0
        )

        injury = st.selectbox(
            "Injury History",
            [0, 1]
        )

    st.markdown("---")

    predict = st.button(
        "🚀 Predict Performance Score",
        use_container_width=True
    )

    if predict:

        st.info("Prediction engine will run in Part 3.")

        st.success("Input captured successfully.")

        st.write("Athlete ID :", athlete_id)
        st.write("Gender :", gender)
        st.write("Sport :", sport)
        st.write("Age :", age)
        st.write("Training Hours :", training_hours)
        st.write("Sleep Hours :", sleep_hours)
        st.write("Calories Burned :", calories)
        st.write("Heart Rate :", heart_rate)
        st.write("Recovery Score :", recovery)
        st.write("Speed :", speed)
        st.write("Distance :", distance)
        st.write("Previous Performance :", previous)
        st.write("Injury History :", injury)
        if predict:

         if model is None or preprocessor is None:

            st.error("Model or Preprocessor not found.")

        else:

            input_df = pd.DataFrame({

                "Athlete_ID": [athlete_id],

                "Age": [age],

                "Gender": [gender],

                "Sport": [sport],

                "Training_Hours": [training_hours],

                "Sleep_Hours": [sleep_hours],

                "Calories_Burned": [calories],

                "Heart_Rate": [heart_rate],

                "Recovery_Score": [recovery],

                "Speed": [speed],

                "Distance": [distance],

                "Previous_Performance": [previous],

                "Injury_History": [injury]

            })

            try:

                processed_data = preprocessor.transform(input_df)

                prediction = model.predict(processed_data)

                score = float(prediction[0])

                st.success("Prediction Completed Successfully!")

                st.metric(
                    "Predicted Performance Score",
                    f"{score:.2f}"
                )

                if score < 33:

                    category = "Low"

                    recommendation = """
                    • Increase training gradually.
                    • Improve recovery time.
                    • Sleep at least 8 hours.
                    """

                elif score < 66:

                    category = "Medium"

                    recommendation = """
                    • Maintain current training.
                    • Focus on recovery.
                    • Monitor performance weekly.
                    """

                else:

                    category = "High"

                    recommendation = """
                    • Excellent performance.
                    • Continue current routine.
                    • Prevent overtraining.
                    """

                st.subheader("Performance Category")

                st.info(category)

                st.subheader("Training Recommendation")

                st.success(recommendation)

            except Exception as e:

                st.error("Prediction Failed")

                st.code(str(e))
                # =========================================================
# MODEL PERFORMANCE PAGE
# =========================================================

if page == "📋 Model Performance":

    st.title("📋 Model Performance Dashboard")

    st.markdown("---")

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("Best Model", "Linear Regression")
    col2.metric("R² Score", "0.5472")
    col3.metric("RMSE", "9.96")
    col4.metric("MAE", "7.74")

    st.markdown("---")

    st.subheader("📊 Model Comparison")

    performance = pd.DataFrame({

        "Model":[
            "Linear Regression",
            "Gradient Boosting",
            "Random Forest",
            "LightGBM",
            "XGBoost",
            "Decision Tree"
        ],

        "R2 Score":[
            0.615,
            0.561,
            0.525,
            0.511,
            0.470,
            -0.042
        ]

    })

    st.dataframe(
        performance,
        use_container_width=True
    )

    st.bar_chart(
        performance.set_index("Model")
    )

    st.markdown("---")

    st.subheader("🏆 Best Hyperparameters")

    st.code("""
Random Search

n_estimators = 150

max_depth = 15

min_samples_split = 10

min_samples_leaf = 1
""")

    st.markdown("---")

    st.subheader("📈 Final Evaluation")

    st.write("""
✔ Mean Absolute Error (MAE) : **7.7383**

✔ Mean Squared Error (MSE) : **99.2102**

✔ Root Mean Squared Error (RMSE) : **9.9604**

✔ R² Score : **0.5472**
""")

    st.markdown("---")

    st.subheader("⭐ Top 10 Important Features")

    features = pd.DataFrame({

        "Feature":[

            "Calories_Burned",

            "Previous_Performance",

            "Recovery_Score",

            "Training_Hours",

            "Injury_History",

            "Distance",

            "Speed",

            "Heart_Rate",

            "Sleep_Hours",

            "Age"

        ],

        "Importance":[

            0.375,

            0.195,

            0.092,

            0.072,

            0.051,

            0.031,

            0.030,

            0.028,

            0.026,

            0.025

        ]

    })

    st.dataframe(
        features,
        use_container_width=True
    )

    st.bar_chart(
        features.set_index("Feature")
    )

    st.success("Machine Learning Model Completed Successfully ✅")
    # =========================================================
# ABOUT PAGE
# =========================================================

if page == "ℹ About":

    st.title("ℹ About This Project")

    st.markdown("---")

    st.header("🏃 Personalized Learning for Professional Sports Training")

    st.write("""
This project predicts an athlete's performance using Machine Learning techniques.
It analyzes training, health, recovery, and historical performance data to estimate
the athlete's future performance score.
""")

    st.markdown("---")

    col1, col2 = st.columns(2)

    with col1:

        st.subheader("🎯 Problem Statement")

        st.write("""
Develop a Machine Learning solution that predicts athlete performance
using historical sports and physiological data.

The goal is to help coaches and athletes make
better training decisions.
""")

    with col2:

        st.subheader("💻 Technologies Used")

        st.write("""
- Python
- Pandas
- NumPy
- Scikit-Learn
- XGBoost
- LightGBM
- Streamlit
- Matplotlib
- Seaborn
""")

    st.markdown("---")

    st.subheader("⚙ Machine Learning Workflow")

    st.write("""
✔ Data Cleaning

✔ Exploratory Data Analysis

✔ Data Preprocessing

✔ Feature Engineering

✔ Model Training

✔ Hyperparameter Tuning

✔ Model Evaluation

✔ Deployment using Streamlit
""")

    st.markdown("---")

    st.subheader("📊 Dataset Information")

    st.metric("Total Athletes", "1000")

    st.metric("Total Features", "19")

    st.metric("Algorithms Compared", "6")

    st.metric("Best Model", "Linear Regression")

    st.markdown("---")

    st.subheader("👨‍💻 Developed By")

    st.success("""
Ashok Sundar

B.E Computer Science Engineering

Rathinam Technical Campus

Machine Learning & Data Science Project
""")

    st.markdown("---")

    st.info("© 2026 Personalized Sports Training using Machine Learning")
  