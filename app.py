"""
Student Study Hours vs. Marks - Simple Linear Regression
-------------------------------------------------------
A beginner-friendly Streamlit web application that loads student study hours
and marks data, explores it visually, trains and evaluates a Simple Linear
Regression model with Scikit-learn, and predicts student marks.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split


# ---------------------------------------------------------------------------
# 1. Page Configuration & Subtle Theme-Safe Styling
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Student Study Hours vs. Marks",
    page_icon="📚",
    layout="wide",
)

st.markdown(
    """
    <style>
    .hero-box {
        padding: 1.4rem 1.6rem;
        border-radius: 12px;
        border: 1px solid rgba(128, 128, 128, 0.25);
        background: linear-gradient(135deg, rgba(59, 130, 246, 0.10), rgba(16, 185, 129, 0.08));
        margin-bottom: 1.25rem;
    }
    .equation-box {
        padding: 1rem 1.25rem;
        border-radius: 10px;
        border-left: 4px solid #2563eb;
        background-color: rgba(37, 99, 235, 0.08);
        font-size: 1.1rem;
        font-weight: 600;
        margin: 0.75rem 0;
    }
    .prediction-highlight {
        padding: 1.25rem 1.5rem;
        border-radius: 12px;
        border: 1px solid rgba(16, 185, 129, 0.45);
        background-color: rgba(16, 185, 129, 0.10);
        margin: 0.75rem 0;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------------------
# 2. Helper Functions for Data Loading, Modeling, and Plotting
# ---------------------------------------------------------------------------
def resolve_dataset_path() -> Path | None:
    """Find scores.csv (or score.csv as fallback) in the project directory."""
    project_dir = Path(__file__).resolve().parent
    for filename in ("scores.csv", "score.csv"):
        candidate = project_dir / filename
        if candidate.is_file():
            return candidate
    return None


@st.cache_data
def load_and_clean_data(csv_path_str: str) -> dict:
    """
    Load the CSV dataset, inspect missing/invalid values, and return clean data
    along with diagnostic counts for display.
    """
    raw_df = pd.read_csv(csv_path_str)
    # Strip extra whitespace from column names in case a CSV has spaces
    raw_df.columns = [col.strip() for col in raw_df.columns]

    required_columns = {"Hours", "Scores"}
    if not required_columns.issubset(set(raw_df.columns)):
        missing_cols = sorted(required_columns - set(raw_df.columns))
        raise ValueError(
            f"Dataset is missing required column(s): {', '.join(missing_cols)}. "
            "Expected columns: 'Hours' and 'Scores'."
        )

    # Keep only the required columns in a predictable order
    working_df = raw_df[["Hours", "Scores"]].copy()
    raw_missing_counts = working_df.isna().sum().to_dict()

    # Safely convert values to numeric; invalid text becomes NaN
    working_df["Hours"] = pd.to_numeric(working_df["Hours"], errors="coerce")
    working_df["Scores"] = pd.to_numeric(working_df["Scores"], errors="coerce")

    # Replace +/- infinity with NaN so invalid values are handled cleanly
    working_df = working_df.replace([np.inf, -np.inf], np.nan)
    post_coerce_missing_counts = working_df.isna().sum().to_dict()

    # Drop any rows that have missing or invalid Hours or Scores
    clean_df = working_df.dropna(subset=["Hours", "Scores"]).reset_index(drop=True)

    return {
        "raw_df": raw_df,
        "clean_df": clean_df,
        "total_rows": len(raw_df),
        "valid_rows": len(clean_df),
        "dropped_rows": len(raw_df) - len(clean_df),
        "raw_missing_counts": raw_missing_counts,
        "post_coerce_missing_counts": post_coerce_missing_counts,
    }


def create_scatter_plot(df: pd.DataFrame) -> plt.Figure:
    """Create a beginner-friendly scatter plot of Study Hours vs. Marks."""
    fig, ax = plt.subplots(figsize=(8, 4.8))
    ax.scatter(
        df["Hours"],
        df["Scores"],
        color="#2563eb",
        edgecolors="white",
        linewidth=0.8,
        s=75,
        alpha=0.9,
        label="Student Records",
    )
    ax.set_title("Study Hours vs. Student Marks", fontsize=14, fontweight="bold", pad=12)
    ax.set_xlabel("Study Hours (Hours)", fontsize=11)
    ax.set_ylabel("Student Marks (Scores)", fontsize=11)
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend(frameon=True)
    fig.tight_layout()
    return fig


def create_regression_plot(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    model: LinearRegression,
) -> plt.Figure:
    """Plot training points, testing points, and the best-fit regression line."""
    fig, ax = plt.subplots(figsize=(8.5, 5.0))

    # Plot actual data points, clearly separated by train and test sets
    ax.scatter(
        X_train.ravel(),
        y_train,
        color="#2563eb",
        edgecolors="white",
        linewidth=0.8,
        s=75,
        label="Actual Data (Training Set)",
        zorder=3,
    )
    ax.scatter(
        X_test.ravel(),
        y_test,
        color="#f59e0b",
        edgecolors="white",
        linewidth=0.8,
        marker="D",
        s=75,
        label="Actual Data (Testing Set)",
        zorder=4,
    )

    # Generate smooth x-values across the full range to draw the regression line
    all_hours = np.concatenate([X_train.ravel(), X_test.ravel()])
    line_x = np.linspace(all_hours.min(), all_hours.max(), 100).reshape(-1, 1)
    line_y = model.predict(line_x)

    ax.plot(
        line_x.ravel(),
        line_y,
        color="#dc2626",
        linewidth=2.5,
        label="Best-Fit Regression Line",
        zorder=2,
    )

    ax.set_title(
        "Simple Linear Regression: Actual Data vs. Best-Fit Line",
        fontsize=14,
        fontweight="bold",
        pad=12,
    )
    ax.set_xlabel("Study Hours (Hours)", fontsize=11)
    ax.set_ylabel("Student Marks (Scores)", fontsize=11)
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend(frameon=True)
    fig.tight_layout()
    return fig


def create_prediction_plot(
    df: pd.DataFrame,
    final_model: LinearRegression,
    pred_925: float,
    user_hours: float,
    user_pred: float,
) -> plt.Figure:
    """Plot the final regression line with the 9.25-hour and custom predictions."""
    fig, ax = plt.subplots(figsize=(8.5, 4.8))

    ax.scatter(
        df["Hours"],
        df["Scores"],
        color="#64748b",
        alpha=0.75,
        edgecolors="white",
        linewidth=0.7,
        s=65,
        label="Actual Dataset Points",
        zorder=2,
    )

    min_x = min(float(df["Hours"].min()), 9.25, user_hours)
    max_x = max(float(df["Hours"].max()), 9.25, user_hours)
    line_x = np.linspace(min_x, max_x, 120).reshape(-1, 1)
    line_y = final_model.predict(line_x)

    ax.plot(
        line_x.ravel(),
        line_y,
        color="#2563eb",
        linewidth=2.2,
        label="Final Regression Line (Full Dataset)",
        zorder=1,
    )

    ax.scatter(
        [9.25],
        [pred_925],
        color="#10b981",
        edgecolors="black",
        linewidth=1.0,
        s=140,
        marker="*",
        label=f"9.25 Hours Prediction ({pred_925:.2f})",
        zorder=4,
    )

    if not np.isclose(user_hours, 9.25):
        ax.scatter(
            [user_hours],
            [user_pred],
            color="#e11d48",
            edgecolors="black",
            linewidth=1.0,
            s=110,
            marker="P",
            label=f"Your Input: {user_hours:.2f} hrs ({user_pred:.2f})",
            zorder=5,
        )

    ax.set_title(
        "Final Model Predictions vs. Historical Data",
        fontsize=14,
        fontweight="bold",
        pad=12,
    )
    ax.set_xlabel("Study Hours (Hours)", fontsize=11)
    ax.set_ylabel("Predicted / Actual Marks (Scores)", fontsize=11)
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend(frameon=True)
    fig.tight_layout()
    return fig


def format_equation(slope: float, intercept: float) -> str:
    """Format the linear equation y = m * x + b cleanly with proper sign."""
    sign = "+" if intercept >= 0 else "-"
    return f"Predicted Marks = {slope:.4f} × Study Hours {sign} {abs(intercept):.4f}"


# ---------------------------------------------------------------------------
# 3. Main Application Layout
# ---------------------------------------------------------------------------
def main() -> None:
    # Hero Header & Introduction
    st.markdown(
        """
        <div class="hero-box">
            <h1 style="margin-bottom: 0.35rem;">📚 Student Study Hours vs. Marks – Simple Linear Regression</h1>
            <p style="margin-bottom: 0; font-size: 1.02rem;">
                A beginner-friendly Machine Learning web app that explores the relationship between
                how many hours a student studies and the marks they score, trains a
                <strong>Simple Linear Regression</strong> model with Scikit-learn, evaluates its accuracy,
                and predicts marks for new study hours.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Sidebar Controls & Project Summary
    with st.sidebar:
        st.header("⚙️ Model Settings")
        test_ratio_pct = st.slider(
            "Testing Set Size (%)",
            min_value=15,
            max_value=35,
            value=20,
            step=5,
            help="Percentage of valid records held back to test the model on unseen data.",
        )
        test_size = test_ratio_pct / 100.0
        st.caption("Random seed is fixed at `random_state = 42` for reproducible results.")

        st.divider()
        st.subheader("🧰 Tech Stack")
        st.markdown(
            "- **Python**\n"
            "- **Pandas** & **NumPy**\n"
            "- **Matplotlib**\n"
            "- **Scikit-learn**\n"
            "- **Streamlit**"
        )

    # Locate and load the dataset safely
    dataset_path = resolve_dataset_path()
    if dataset_path is None:
        st.error(
            "Could not find `scores.csv` (or `score.csv`) in the project directory. "
            "Please place the dataset file next to `app.py` and refresh the page."
        )
        st.stop()

    try:
        data_info = load_and_clean_data(str(dataset_path))
    except Exception as exc:
        st.error(f"Failed to load or validate `{dataset_path.name}`: {exc}")
        st.stop()

    clean_df: pd.DataFrame = data_info["clean_df"]

    # Validate that enough clean records exist to split and fit a line
    if len(clean_df) < 5 or clean_df["Hours"].nunique() < 2:
        st.error(
            "There are not enough valid records (with at least 2 distinct `Hours` values) "
            "to train and evaluate a Linear Regression model."
        )
        st.stop()

    # -----------------------------------------------------------------------
    # Section 1: Data Loading & Inspection
    # -----------------------------------------------------------------------
    st.header("1. Data Loading & Dataset Overview")
    st.caption(f"Loaded from `{dataset_path.name}` using Pandas.")

    m1, m2, m3 = st.columns(3)
    m1.metric("Total Rows Loaded", data_info["total_rows"])
    m2.metric("Valid Records Used", data_info["valid_rows"])
    m3.metric("Missing / Invalid Rows Removed", data_info["dropped_rows"])

    col_preview, col_missing = st.columns([1.3, 1.0])
    with col_preview:
        st.subheader("Dataset Preview")
        st.dataframe(clean_df, width="stretch", height=300)

    with col_missing:
        st.subheader("Missing & Invalid Value Check")
        missing_df = pd.DataFrame(
            {
                "Column": ["Hours", "Scores"],
                "Missing in Raw CSV": [
                    data_info["raw_missing_counts"]["Hours"],
                    data_info["raw_missing_counts"]["Scores"],
                ],
                "Missing / Invalid After Numeric Check": [
                    data_info["post_coerce_missing_counts"]["Hours"],
                    data_info["post_coerce_missing_counts"]["Scores"],
                ],
            }
        )
        st.dataframe(missing_df, width="stretch", hide_index=True)

        if data_info["dropped_rows"] == 0:
            st.success("All records are valid numeric values with zero missing entries.")
        else:
            st.warning(
                f"Removed {data_info['dropped_rows']} row(s) containing missing or non-numeric values "
                "before training the model."
            )

    st.subheader("Basic Descriptive Statistics")
    st.dataframe(clean_df.describe().T, width="stretch")

    st.divider()

    # -----------------------------------------------------------------------
    # Section 2: Exploratory Data Visualization
    # -----------------------------------------------------------------------
    st.header("2. Data Visualization (Scatter Plot)")
    st.write(
        "Before fitting a model, we plot **Study Hours** (X-axis) against **Student Marks** (Y-axis) "
        "to check whether a linear pattern exists."
    )
    scatter_fig = create_scatter_plot(clean_df)
    st.pyplot(scatter_fig)
    plt.close(scatter_fig)

    st.divider()

    # -----------------------------------------------------------------------
    # Section 3: Linear Regression (Train / Test Split)
    # -----------------------------------------------------------------------
    st.header("3. Simple Linear Regression Model (Train / Test Split)")

    with st.expander("Why do we split data into Training and Testing sets?", expanded=True):
        st.markdown(
            """
            - **Training Set:** The portion of the data the model studies to learn the straight-line
              relationship between study hours and marks.
            - **Testing Set:** Data kept hidden during training and used afterward to check how well
              the model predicts marks for **new, unseen students**. This helps verify the model
              generalizes instead of just memorizing the training examples.
            """
        )

    # Prepare 2D feature matrix X and 1D target vector y
    X = clean_df[["Hours"]].to_numpy()
    y = clean_df["Scores"].to_numpy()

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=42
    )

    if len(np.unique(X_train)) < 2:
        st.error("Training split has fewer than 2 unique study hour values; adjust the test split size.")
        st.stop()

    # Fit Linear Regression on training data only
    eval_model = LinearRegression()
    eval_model.fit(X_train, y_train)

    train_slope = float(eval_model.coef_[0])
    train_intercept = float(eval_model.intercept_)
    train_equation = format_equation(train_slope, train_intercept)

    s1, s2, s3, s4 = st.columns(4)
    s1.metric("Training Samples", len(X_train))
    s2.metric("Testing Samples", len(X_test))
    s3.metric("Slope (m)", f"{train_slope:.4f}")
    s4.metric("Intercept (b)", f"{train_intercept:.4f}")

    st.markdown(
        f'<div class="equation-box">Regression Equation (Training Model): &nbsp; {train_equation}</div>',
        unsafe_allow_html=True,
    )
    st.write(
        f"In simple terms, the slope of **{train_slope:.2f}** means that for each additional hour of study, "
        f"predicted marks increase by roughly **{train_slope:.2f} points**."
    )

    st.divider()

    # -----------------------------------------------------------------------
    # Section 4: Regression Line Visualization
    # -----------------------------------------------------------------------
    st.header("4. Regression Line Visualization")
    st.write(
        "The chart below distinguishes the actual **training points** (blue circles) and "
        "**testing points** (amber diamonds) from the **best-fit regression line** (red line)."
    )
    reg_fig = create_regression_plot(X_train, y_train, X_test, y_test, eval_model)
    st.pyplot(reg_fig)
    plt.close(reg_fig)

    st.divider()

    # -----------------------------------------------------------------------
    # Section 5: Model Evaluation Metrics
    # -----------------------------------------------------------------------
    st.header("5. Model Evaluation on Testing Data")

    y_pred_test = eval_model.predict(X_test)
    mae = float(mean_absolute_error(y_test, y_pred_test))
    mse = float(mean_squared_error(y_test, y_pred_test))
    rmse = float(np.sqrt(mse))
    r2 = float(r2_score(y_test, y_pred_test)) if len(y_test) >= 2 else float("nan")

    e1, e2, e3, e4 = st.columns(4)
    e1.metric("MAE (Mean Absolute Error)", f"{mae:.2f}")
    e2.metric("MSE (Mean Squared Error)", f"{mse:.2f}")
    e3.metric("RMSE (Root Mean Squared Error)", f"{rmse:.2f}")
    e4.metric("R-squared (R²)", f"{r2:.4f}" if not np.isnan(r2) else "N/A")

    col_metrics_explain, col_test_table = st.columns([1.2, 1.0])
    with col_metrics_explain:
        st.subheader("What These Metrics Mean in Simple Language")
        st.markdown(
            f"""
            - **MAE ({mae:.2f}):** On average, the model's predictions on the test set are off by about **{mae:.2f} marks** (ignoring whether too high or too low).
            - **MSE ({mse:.2f}):** Squares each prediction error before averaging them, which penalizes larger mistakes more heavily.
            - **RMSE ({rmse:.2f}):** The square root of MSE, bringing the error back to the same unit as marks (**~{rmse:.2f} marks**).
            - **R-squared ({r2:.4f}):** Measures how well the regression line explains the variation in student marks. A value close to `1.0` means study hours explain most of the difference in scores (here, **{r2 * 100:.1f}%** of the variance on the test set).
            """
        )

    with col_test_table:
        st.subheader("Actual vs. Predicted (Test Set)")
        comparison_df = pd.DataFrame(
            {
                "Study Hours": X_test.ravel(),
                "Actual Marks": y_test,
                "Predicted Marks": np.round(y_pred_test, 2),
                "Error (Actual - Pred)": np.round(y_test - y_pred_test, 2),
            }
        )
        st.dataframe(comparison_df, width="stretch", hide_index=True)

    st.divider()

    # -----------------------------------------------------------------------
    # Section 6: Final Model (Full Dataset) & Required Predictions
    # -----------------------------------------------------------------------
    st.header("6. Final Model & Student Marks Predictions")
    st.write(
        "After evaluating performance on the train/test split, we train the **final Simple Linear Regression model** "
        "on **100% of the valid dataset** so it learns from every available student record."
    )

    final_model = LinearRegression()
    final_model.fit(X, y)

    final_slope = float(final_model.coef_[0])
    final_intercept = float(final_model.intercept_)
    final_equation = format_equation(final_slope, final_intercept)

    st.markdown(
        f'<div class="equation-box">Final Model Equation (All {len(clean_df)} Records): &nbsp; {final_equation}</div>',
        unsafe_allow_html=True,
    )

    # Required prediction for 9.25 study hours (computed dynamically, never hardcoded)
    target_hours = 9.25
    pred_925 = float(final_model.predict(np.array([[target_hours]]))[0])

    st.markdown(
        f"""
        <div class="prediction-highlight">
            <h3 style="margin-top: 0; margin-bottom: 0.3rem;">🎯 Required Prediction: 9.25 Study Hours</h3>
            <p style="font-size: 1.25rem; margin-bottom: 0.25rem;">
                A student who studies <strong>{target_hours:.2f} hours</strong> is predicted to score
                <strong>{pred_925:.2f} marks</strong>.
            </p>
            <p style="margin-bottom: 0; opacity: 0.85; font-size: 0.92rem;">
                Calculated dynamically from the final Linear Regression model trained on all {len(clean_df)} valid records.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Interactive user prediction section
    st.subheader("🔮 Try Your Own Study Hours")
    col_input, col_output = st.columns([1.0, 1.3])
    with col_input:
        user_hours = st.number_input(
            "Enter number of study hours:",
            min_value=0.0,
            max_value=24.0,
            value=6.50,
            step=0.25,
            format="%.2f",
            help="Enter a realistic daily study duration between 0 and 24 hours.",
        )
        user_prediction = float(final_model.predict(np.array([[user_hours]]))[0])

        st.metric(
            label=f"Predicted Marks for {user_hours:.2f} Hours",
            value=f"{user_prediction:.2f}",
        )
        if user_prediction > 100:
            st.info(
                "Note: Because Simple Linear Regression is an unbounded straight line, "
                "high study hours can extrapolate above 100 marks."
            )
        elif user_prediction < 0:
            st.info(
                "Note: Very low study hours can extrapolate below 0 on an unbounded linear line."
            )

    with col_output:
        pred_fig = create_prediction_plot(
            clean_df, final_model, pred_925, user_hours, user_prediction
        )
        st.pyplot(pred_fig)
        plt.close(pred_fig)

    st.divider()

    # -----------------------------------------------------------------------
    # Section 7: Conclusion
    # -----------------------------------------------------------------------
    st.header("7. Conclusion")
    correlation = float(clean_df["Hours"].corr(clean_df["Scores"]))
    direction = "strong positive" if correlation >= 0.7 else ("positive" if correlation > 0 else "negative")

    st.success(
        f"Across the {len(clean_df)} valid student records in `{dataset_path.name}`, there is a "
        f"**{direction} linear relationship** between study hours and marks "
        f"(Pearson correlation `r = {correlation:.4f}`). "
        f"Using the final model (`{final_equation}`), every extra hour of study adds about "
        f"**{final_slope:.2f} marks**, and the evaluation model achieved an **$R^2$ of {r2:.4f}** "
        f"with an **RMSE of {rmse:.2f} marks** on unseen test data."
    )


if __name__ == "__main__":
    main()
