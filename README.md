# Student Study Hours vs. Marks – Simple Linear Regression

A beginner-friendly machine learning project built with **Python**, **Pandas**, **NumPy**, **Matplotlib**, **Scikit-learn**, and **Streamlit**. It trains a Simple Linear Regression model on the Kaggle Student Study Hours dataset to predict student marks based on study hours.

## Features

- **Data Loading & Cleaning:** Loads `scores.csv` (or `score.csv`), displays total and valid record counts, checks for missing/invalid values, and shows descriptive statistics.
- **Data Visualization:** Plots `Hours` vs. `Scores` as a clean scatter plot.
- **Train/Test Modeling:** Splits the dataset into training and testing sets, explains why splitting matters, and computes the slope, intercept, and regression equation.
- **Regression Line Plot:** Clearly distinguishes actual training/testing points from the best-fit regression line.
- **Model Evaluation:** Calculates **MAE**, **MSE**, **RMSE**, and **R-squared ($R^2$)** with plain-language explanations and an Actual vs. Predicted table.
- **Final Model & Predictions:** Trains a final model on the full valid dataset, highlights the predicted score for **9.25 study hours**, and lets users test custom study hours interactively.

## Project Structure

```text
Student-Linear-Regression/
├── app.py              # Main Streamlit application
├── requirements.txt    # Python dependencies for local & Streamlit Cloud runs
├── README.md           # Project documentation
└── score.csv           # Student study hours & marks dataset (also supports scores.csv)
```

> **Note:** `app.py` automatically checks for `scores.csv` first and falls back to `score.csv` if present.

## Run Locally

1. Create and activate a virtual environment (recommended):
   ```bash
   python -m venv .venv
   # Windows PowerShell:
   .venv\Scripts\Activate.ps1
   # macOS / Linux:
   source .venv/bin/activate
   ```

2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

3. Start the Streamlit app:
   ```bash
   streamlit run app.py
   ```

## Deploy on Streamlit Community Cloud

1. Push `app.py`, `requirements.txt`, `README.md`, and `score.csv` (or `scores.csv`) to a GitHub repository.
2. Sign in to [Streamlit Community Cloud](https://share.streamlit.io/) and click **New app**.
3. Select your repository, branch, and set the main file path to `app.py`.
4. Click **Deploy** — Streamlit Cloud will install packages from `requirements.txt` automatically.
