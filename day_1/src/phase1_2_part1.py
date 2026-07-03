import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

# Load the dataset
from pathlib import Path

data_path = Path(__file__).resolve().parent.parent / "data" / "Athlete_Performance_Cleaned_Dataset.xlsx"
df = pd.read_excel(data_path)

print("Dataset loaded successfully.")
