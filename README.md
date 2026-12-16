# Spotify Song Energy Prediction using Machine Learning 🎵

## About This Repository

This repository documents my hands-on learning journey in **Machine Learning Fundamentals** as part of my internship.

Through this project, I explored the fundamental concepts of Machine Learning and applied them to a real-world dataset to understand the complete workflow, from data preprocessing and model training to evaluation and prediction.

The project focuses on predicting the energy level of Spotify songs using different Machine Learning regression algorithms.

## Project Objective

To build and evaluate Machine Learning regression models that predict the energy of a Spotify track based on its audio features.

**Target Variable:** Energy

## Concepts & Technologies Learned

- Data Handling and Exploratory Data Analysis (EDA)
- Data Cleaning and Preprocessing
- Feature Engineering
- Numerical and Categorical Feature Handling
- Standardization and One-Hot Encoding
- Linear and Polynomial Regression
- Decision Tree and Random Forest Regression
- Model Training and Evaluation
- Model Serialization using Pickle
- Logging in Python
- Building Prediction APIs using FastAPI
- Input Validation using Pydantic

## Machine Learning Models

The following regression algorithms were explored and implemented:

1. Linear Regression
2. Polynomial Regression
3. Decision Tree Regression
4. Random Forest Regression

Model performance was evaluated using:
- R² Score
- Mean Absolute Error (MAE)
- Mean Squared Error (MSE)

## Project Structure

```text
Spotify-Energy-Prediction/
│
├── ML.py
├── main.py
├── prediction.py
├── log_config.py
│
├── genres_v2.csv
│
├── linear_model.pkl
├── polynomial_model.pkl
├── decision_tree_model.pkl
├── random_forest_model.pkl
├── polynomial_weights.h5
│
├── model_comparison.png
├── polynomial_actual_vs_predicted.png
│
├── .gitignore
└── README.md
```

## API Development

A REST API was developed using **FastAPI** to make predictions using the trained Machine Learning model.

The API includes:
- Input validation using Pydantic.
- Loading the trained model.
- Accepting song audio features as input.
- Returning the predicted energy value.

FastAPI interactive documentation can be accessed at:

`http://127.0.0.1:8000/docs`

## Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- Scikit-learn
- FastAPI
- Pydantic
- Pickle
- VS Code
- Git & GitHub

## Key Learnings

Through this project, I gained practical exposure to:

- Understanding the end-to-end Machine Learning workflow.
- Comparing different regression algorithms.
- Understanding how preprocessing affects model performance.
- Evaluating models using different performance metrics.
- Saving and loading trained Machine Learning models.
- Integrating a trained model with a FastAPI application.

## Learning Journey

This project represents my initial hands-on exploration of Machine Learning fundamentals and serves as a foundation for building more advanced AI/ML projects in the future.

**More projects and learnings to come! 🚀**

---

*Developed as part of my Machine Learning internship learning journey.*
