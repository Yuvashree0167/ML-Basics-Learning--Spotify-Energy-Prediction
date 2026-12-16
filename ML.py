"""
Spotify Song Energy Prediction using Machine Learning.

This project:
1. Loads and explores the Spotify dataset.
2. Performs data cleaning and preprocessing.
3. Trains Linear, Polynomial, Decision Tree,
   and Random Forest regression models.
4. Evaluates model performance.
5. Saves trained models using Pickle.
6. Visualizes and compares model performance.

Target Variable:
    Energy

Dataset:
    genres_v2.csv
"""

# 1. Data handling and numerical operations
import pandas as pd
import numpy as np
import io
# 2. Data visualization
import matplotlib.pyplot as plt
# 3. Logging
import logging
# 4. Machine learning preprocessing
from sklearn.base import clone
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import (
    StandardScaler,
    OneHotEncoder,
    PolynomialFeatures
)
from sklearn.pipeline import make_pipeline
# 5. Regression models
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
# 6. Model evaluation
from sklearn.metrics import (
    r2_score,
    mean_squared_error,
    mean_absolute_error
)
# 7. Model serialization
import pickle

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
    force=True,
)
logger = logging.getLogger(__name__)

# ---------- Load ----------
logger.info("Dataset loading started")
try:
    dataset = pd.read_csv("genres_v2.csv", low_memory=False)
    logger.info("Dataset loaded successfully")
except FileNotFoundError:
    logger.error("genres_v2.csv not found. Check the file name and folder.")
    raise
except Exception:
    logger.exception("Failed to load dataset")
    raise

"""EDA--Exploratory Data Analysis"""
logger.info(f"Dataset shape: {dataset.shape}")
logger.info(f"Columns: {list(dataset.columns)}")
logger.info(f"Data types:\n{dataset.dtypes}")

buffer = io.StringIO()
dataset.info(buf=buffer)
logger.info(f"Dataset info:\n{buffer.getvalue()}")

logger.info(f"First 5 rows:\n{dataset.head()}")
logger.info(f"Summary statistics:\n{dataset.describe()}")
logger.info(f"Missing values:\n{dataset.isna().sum()}")
logger.info(f"Duplicate ids: {dataset.duplicated(subset='id').sum()}")
logger.info(f"Correlation:\n{dataset[['loudness', 'energy']].corr()}")

cols = ["loudness", "acousticness", "danceability", "energy"]
stats = dataset[cols].agg(["count", "mean", "median", "std", "min", "max", "skew"]).T
logger.info(f"Key statistics:\n{stats}")

dataset = dataset.drop_duplicates(subset="id")
logger.info(f"Duplicates removed, new shape: {dataset.shape}")

num_cols = ["loudness", "acousticness", "danceability", "speechiness",
            "instrumentalness", "liveness", "valence", "tempo", "duration_ms"]
cat_cols = ["key", "mode", "time_signature", "genre"]

try:
    X = dataset[num_cols + cat_cols]
    y = dataset["energy"]
except KeyError:
    logger.exception("A required column is missing from the dataset")
    raise

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
logger.info(f"Data split: train={len(X_train)}, test={len(X_test)}")

""" Linear regression: scaling + encoding"""
preprocess_lin = ColumnTransformer([
    ("num", StandardScaler(), num_cols),
    ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols),
])
regressor = make_pipeline(preprocess_lin, LinearRegression())

logger.info("Linear regression training started")
try:
    regressor.fit(X_train, y_train)
except Exception:
    logger.exception("Linear regression training failed")
    raise
logger.info("Linear regression training completed")

"""Polynomial regression: polynomial features + scaling + encoding"""
preprocess_poly = ColumnTransformer([
    ("num", make_pipeline(PolynomialFeatures(degree=2, include_bias=False),
                          StandardScaler()), num_cols),
    ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols),
])
lin_reg = make_pipeline(preprocess_poly, LinearRegression())

logger.info("Polynomial regression training started")
try:
    lin_reg.fit(X_train, y_train)
except Exception:
    logger.exception("Polynomial regression training failed")
    raise
logger.info("Polynomial regression training completed")

# Predictions on the test data
y_pred_lin = regressor.predict(X_test)
y_pred_poly = lin_reg.predict(X_test)
logger.info("Predictions completed")

# Plot 1: linear regression, actual vs predicted
plt.figure()
plt.scatter(y_pred_lin, y_test, s=3, alpha=0.2, color="red")
plt.plot([0, 1], [0, 1], color="blue")
plt.title("Linear Regression")
plt.xlabel("Predicted energy")
plt.ylabel("Actual energy")
plt.savefig("linear_actual_vs_predicted.png", dpi=130)
plt.show()

# Plot 2: polynomial regression, actual vs predicted
plt.figure()
plt.scatter(y_pred_poly, y_test, s=3, alpha=0.2, color="red")
plt.plot([0, 1], [0, 1], color="blue")
plt.title("Polynomial Regression (degree 2)")
plt.xlabel("Predicted energy")
plt.ylabel("Actual energy")
plt.savefig("polynomial_actual_vs_predicted.png", dpi=130)
plt.show()

# Save the whole pipeline (scaling + encoding + weights)
try:
    with open("linear_model.pkl", "wb") as f:
        pickle.dump(regressor, f)

    with open("polynomial_model.pkl", "wb") as f:
        pickle.dump(lin_reg, f)      # lin_reg is your polynomial model
    logger.info("Models saved as pickle files")
except (OSError, pickle.PicklingError):
    logger.exception("Could not save the models")
    raise

# Load one back and check that it gives the same predictions
try:
    with open("polynomial_model.pkl", "rb") as f:
        loaded_model = pickle.load(f)
except FileNotFoundError:
    logger.error("Model file not found. Train and save it first.")
    raise
except (pickle.UnpicklingError, EOFError):
    logger.exception("Model file is corrupted")
    raise

same = np.allclose(loaded_model.predict(X_test), y_pred_poly)
logger.info(f"Loaded model matches original: {same}")

# Linear Regression
logger.info("--- Linear Regression ---")
logger.info("R2 Score: %s", r2_score(y_test, y_pred_lin))
logger.info("MAE: %s", mean_absolute_error(y_test, y_pred_lin))
logger.info("MSE: %s", mean_squared_error(y_test, y_pred_lin))

# Polynomial Regression
logger.info("--- Polynomial Regression ---")
logger.info("R2 Score: %s", r2_score(y_test, y_pred_poly))
logger.info("MAE: %s", mean_absolute_error(y_test, y_pred_poly))
logger.info("MSE: %s", mean_squared_error(y_test, y_pred_poly))

# Train/Test R2 comparison
logger.info("LINEAR REGRESSION")
logger.info("Train R2: %s", regressor.score(X_train, y_train))
logger.info("Test R2: %s", regressor.score(X_test, y_test))

logger.info("POLYNOMIAL REGRESSION")
logger.info("Train R2: %s", lin_reg.score(X_train, y_train))
logger.info("Test R2: %s", lin_reg.score(X_test, y_test))

# Decision Tree and Random Forest (clone gives each its own preprocessing)
tree_model = make_pipeline(
    clone(preprocess_lin),
    DecisionTreeRegressor(max_depth=10, random_state=42))

forest_model = make_pipeline(
    clone(preprocess_lin),
    RandomForestRegressor(n_estimators=100, min_samples_leaf=5,
                          random_state=42, n_jobs=-1))

for name, model, filename in [
        ("Decision Tree", tree_model, "decision_tree_model.pkl"),
        ("Random Forest", forest_model, "random_forest_model.pkl")]:

    logger.info(f"{name} training started")
    try:
        model.fit(X_train, y_train)
    except Exception:
        logger.exception(f"{name} training failed")
        raise
    logger.info(f"{name} training completed")

    pred = model.predict(X_test)
    train_r2 = model.score(X_train, y_train)
    test_r2 = r2_score(y_test, pred)
    logger.info(f"{name}: train R2={train_r2:.3f}, test R2={test_r2:.3f}")
    logger.info(f"{name}: MAE={mean_absolute_error(y_test, pred):.3f}, "
                f"MSE={mean_squared_error(y_test, pred):.3f}")

    try:
        with open(filename, "wb") as f:
            pickle.dump(model, f)
        logger.info(f"{name} saved to {filename}")
    except (OSError, pickle.PicklingError):
        logger.exception(f"Could not save {name}")
        raise

    plt.figure()
    plt.scatter(pred, y_test, s=3, alpha=0.2, color="red")
    plt.plot([0, 1], [0, 1], color="blue")
    plt.title(name)
    plt.xlabel("Predicted energy")
    plt.ylabel("Actual energy")
    plt.savefig(f"{name.lower().replace(' ', '_')}_plot.png", dpi=130)
    plt.show()

# Model comparison (outside the loop, so it runs once)
models = {"Linear": regressor, "Polynomial": lin_reg,
          "Decision Tree": tree_model, "Random Forest": forest_model}
scores = [m.score(X_test, y_test) for m in models.values()]

plt.figure()
plt.bar(list(models.keys()), scores)
plt.title("Model comparison")
plt.ylabel("Test R2")
plt.ylim(0, 1)
plt.savefig("model_comparison.png", dpi=130)
plt.show()
logger.info("Model comparison chart saved")