import streamlit as st
import pandas as pd
import numpy as np
import joblib
from pathlib import Path
import matplotlib.pyplot as plt
import seaborn as sns

st.set_page_config(
    page_title="Bank Marketing Intelligence System",
    page_icon="🏦",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>

.stApp {
    background-color: #0f172a;
    color: #f8fafc;
}

[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #111827, #0f172a);
    border-right: 1px solid #334155;
}

[data-testid="stSidebar"] h1 {
    color: #38bdf8;
}

h1 {
    color: #38bdf8 !important;
    font-weight: 800 !important;
}

h2, h3 {
    color: #e2e8f0 !important;
}

[data-testid="stMetric"] {
    background: linear-gradient(135deg, #1e293b, #172554);
    border: 1px solid #334155;
    padding: 20px;
    border-radius: 15px;
    box-shadow: 0 4px 15px rgba(0, 0, 0, 0.2);
}

[data-testid="stMetricValue"] {
    color: #38bdf8;
    font-weight: 700;
}

[data-testid="stMetricLabel"] {
    color: #cbd5e1;
}

.stButton > button,
.stFormSubmitButton > button,
.stDownloadButton > button {
    background: linear-gradient(90deg, #2563eb, #0891b2);
    color: white;
    border: none;
    border-radius: 10px;
    padding: 10px 24px;
    font-weight: 600;
    transition: 0.3s;
}

.stButton > button:hover,
.stFormSubmitButton > button:hover,
.stDownloadButton > button:hover {
    background: linear-gradient(90deg, #0891b2, #2563eb);
    color: white;
    box-shadow: 0 0 15px #2563eb66;
}

[data-testid="stForm"] {
    background-color: #1e293b;
    border: 1px solid #334155;
    border-radius: 15px;
    padding: 25px;
}

[data-testid="stFileUploader"] {
    background-color: #1e293b;
    padding: 20px;
    border-radius: 12px;
}

[data-testid="stDataFrame"] {
    border: 1px solid #334155;
    border-radius: 10px;
    overflow: hidden;
}

[data-testid="stSidebar"] [data-testid="stRadio"] label {
    display: flex;
    align-items: center;
    background-color: #1e293b;
    color: #cbd5e1;
    padding: 12px 15px;
    margin-bottom: 8px;
    border-radius: 10px;
    border: 1px solid transparent;
    transition: all 0.3s ease;
    cursor: pointer;
}

[data-testid="stSidebar"] [data-testid="stRadio"] label:hover {
    background-color: #1e3a5f;
    border-color: #38bdf8;
    transform: translateX(4px);
}

[data-testid="stSidebar"] [data-testid="stRadio"] label:has(input:checked) {
    background-color: #1e3a5f;
    border-left: 4px solid #38bdf8;
}

[data-testid="stSidebar"] [data-testid="stRadio"] label p {
    color: #e2e8f0;
    font-size: 15px;
    font-weight: 500;
}

hr {
    border-color: #334155;
}

</style>
""", unsafe_allow_html=True)

BASE_DIR = Path(__file__).resolve().parent

@st.cache_resource
def load_model():
    model = joblib.load(BASE_DIR / "model.joblib")
    preprocessor = joblib.load(BASE_DIR / "preprocessor.joblib")
    threshold = joblib.load(BASE_DIR / "threshold.joblib")
    return model, preprocessor, float(threshold)

try:
    model, preprocessor, threshold = load_model()
except Exception as e:
    st.error(f"Unable to load model files: {e}")
    st.stop()

required_columns = [
    "age", "job", "marital", "education",
    "default", "balance", "housing", "loan",
    "pdays", "previous", "poutcome"
]

numeric_columns = [
    "age", "balance", "pdays", "previous"
]

categorical_columns = [
    "job", "marital", "education", "default",
    "housing", "loan", "poutcome"
]

category_options = {
    "job": [
        "admin.", "blue-collar", "entrepreneur",
        "housemaid", "management", "retired",
        "self-employed", "services", "student",
        "technician", "unemployed", "unknown"
    ],
    "marital": ["single", "married", "divorced"],
    "education": ["primary", "secondary", "tertiary", "unknown"],
    "default": ["no", "yes"],
    "housing": ["no", "yes"],
    "loan": ["no", "yes"],
    "poutcome": ["unknown", "success", "failure", "other"]
}

def prepare_customer_data(df):
    customer_data = df[required_columns].copy()

    customer_data = customer_data.replace(
        r"^\s*$", np.nan, regex=True
    )

    for column in numeric_columns:
        customer_data[column] = pd.to_numeric(
            customer_data[column], errors="coerce"
        )

    for column in categorical_columns:
        customer_data[column] = (
            customer_data[column]
            .astype("string")
            .str.strip()
            .str.lower()
        )

    missing = customer_data.isnull().sum()
    missing = missing[missing > 0]

    if not missing.empty:
        details = ", ".join(
            f"{column}: {count}"
            for column, count in missing.items()
        )
        raise ValueError(
            f"Missing or invalid input values: {details}"
        )

    if not np.isfinite(
        customer_data[numeric_columns].to_numpy(dtype=float)
    ).all():
        raise ValueError("Numerical columns contain infinite values.")

    for column in categorical_columns:
        invalid = ~customer_data[column].isin(category_options[column])

        if invalid.any():
            values = customer_data.loc[invalid, column].unique()
            raise ValueError(
                f"Invalid values in {column}: {', '.join(map(str, values))}"
            )

        customer_data[column] = customer_data[column].astype(object)

    if (customer_data["age"] <= 0).any():
        raise ValueError("Age must be greater than zero.")

    if (customer_data["pdays"] < -1).any():
        raise ValueError("pdays cannot be less than -1.")

    if (customer_data["previous"] < 0).any():
        raise ValueError("Previous contacts cannot be negative.")

    customer_data["previously_contacted"] = (
        customer_data["pdays"] != -1
    ).astype(int)

    customer_data["total_loans"] = (
        (customer_data["housing"] == "yes").astype(int)
        + (customer_data["loan"] == "yes").astype(int)
    )

    customer_data["negative_balance"] = (
        customer_data["balance"] < 0
    ).astype(int)

    return customer_data

def predict_customers(customer_data):
    processed_data = preprocessor.transform(customer_data)

    positive_class_index = list(model.classes_).index(1)

    probabilities = model.predict_proba(
        processed_data
    )[:, positive_class_index]

    predictions = (probabilities >= threshold).astype(int)

    return probabilities, predictions

st.title("🏦 Bank Marketing Intelligence System")

st.write("Machine Learning Powered Customer Subscription Prediction")

st.success("Machine Learning Model Loaded Successfully!")

col1, col2, col3 = st.columns(3)

col1.metric("Algorithm", "Random Forest")
col2.metric("Model Status", "Active")
col3.metric("Decision Threshold", f"{threshold:.2%}")

with st.sidebar:
    st.title("🏦 Bank Intelligence")
    st.caption("MARKETING INTELLIGENCE PLATFORM")

    st.divider()

    icons = {
        "Home": "🏠",
        "Customer Prediction": "👤",
        "Bulk Prediction": "📁",
        "Model Performance": "📊",
        "Feature Importance": "📈",
        "About Project": "ℹ️"
    }

    page = st.radio(
        "Navigation",
        list(icons.keys()),
        format_func=lambda option: f"{icons[option]}  {option}",
        label_visibility="collapsed"
    )

    st.divider()

    st.caption("SYSTEM STATUS")
    st.success("● Model Online")

    st.write("Algorithm: Random Forest")
    st.write(f"Threshold: {threshold:.2%}")

    st.divider()

    st.caption("Developed by Jafar Shaik")
    st.caption("Machine Learning Project")

if page == "Home":
    st.header("Welcome to Bank Marketing Intelligence System")

    st.markdown("""
    This application uses Machine Learning to help banks identify
    customers who are more likely to subscribe to a term deposit.

    The system supports targeted marketing, customer analysis
    and data-driven decision-making.
    """)

    st.divider()

    col1, col2, col3 = st.columns(3)

    col1.metric("ML Algorithm", "Random Forest")
    col2.metric("Input Features", 14)
    col3.metric("Decision Threshold", f"{threshold:.2%}")

    st.subheader("Application Features")

    col1, col2 = st.columns(2)

    with col1:
        st.info("👤 Individual Customer Prediction")
        st.write("Predict subscription interest using customer details.")

        st.info("📊 Model Performance")
        st.write("Analyze accuracy, precision, recall and F1-score.")

        st.info("🔍 Dataset Analysis")
        st.write("Identify missing values, unknown values and duplicates.")

    with col2:
        st.info("📁 Bulk Customer Prediction")
        st.write("Upload a CSV file and predict multiple customers.")

        st.info("📈 Feature Importance")
        st.write("Explore the most influential customer features.")

        st.info("📥 Download Reports")
        st.write("Download prediction results and dataset analysis.")

    st.divider()

    st.subheader("Business Objectives")

    st.markdown("""
    - Identify potential term deposit subscribers.
    - Reduce unnecessary marketing calls.
    - Improve customer targeting.
    - Support data-driven marketing decisions.
    """)

    st.success("Select an option from the sidebar to get started.")

elif page == "Customer Prediction":
    st.header("Individual Customer Prediction")

    st.write("Enter customer details to predict subscription interest.")

    with st.form("customer_form"):
        col1, col2, col3 = st.columns(3)

        with col1:
            age = st.number_input(
                "Age", min_value=18, max_value=100, value=30
            )

            job = st.selectbox("Job", category_options["job"])

            marital = st.selectbox(
                "Marital Status", category_options["marital"]
            )

            education = st.selectbox(
                "Education", category_options["education"]
            )

        with col2:
            default = st.selectbox(
                "Credit Default", category_options["default"]
            )

            balance = st.number_input("Bank Balance (€)", value=0)

            housing = st.selectbox(
                "Housing Loan", category_options["housing"]
            )

            loan = st.selectbox(
                "Personal Loan", category_options["loan"]
            )

        with col3:
            pdays = st.number_input(
                "Days Since Previous Contact",
                min_value=-1,
                value=-1
            )

            previous = st.number_input(
                "Number of Previous Contacts",
                min_value=0,
                value=0
            )

            poutcome = st.selectbox(
                "Previous Campaign Outcome",
                category_options["poutcome"]
            )

        submitted = st.form_submit_button(
            "Predict Subscription", type="primary"
        )

    if submitted:
        try:
            new_customer = pd.DataFrame({
                "age": [age],
                "job": [job],
                "marital": [marital],
                "education": [education],
                "default": [default],
                "balance": [balance],
                "housing": [housing],
                "loan": [loan],
                "pdays": [pdays],
                "previous": [previous],
                "poutcome": [poutcome]
            })

            customer_data = prepare_customer_data(new_customer)

            probabilities, predictions = predict_customers(
                customer_data
            )

            probability = probabilities[0]
            prediction = predictions[0]

            st.divider()
            st.subheader("Prediction Results")

            if prediction == 1:
                st.success("Customer is likely to subscribe")
            else:
                st.warning("Customer is unlikely to subscribe")

            c1, c2, c3 = st.columns(3)

            c1.metric(
                "Subscription Score", f"{probability:.2%}"
            )

            c2.metric(
                "Non-Subscription Score", f"{1 - probability:.2%}"
            )

            c3.metric(
                "Decision Threshold", f"{threshold:.2%}"
            )

            st.progress(float(probability))

            st.caption(
                "Model scores are not calibrated real-world probabilities."
            )

            st.subheader("Customer Details")
            st.dataframe(customer_data, hide_index=True)

        except Exception as e:
            st.error(f"Prediction failed: {e}")

elif page == "Bulk Prediction":
    st.header("Bulk Customer Prediction")

    st.write(
        "Upload a CSV dataset to analyze data quality "
        "and predict customer subscriptions."
    )

    with st.expander("Required Dataset Columns"):
        st.write(", ".join(required_columns))

    uploaded_file = st.file_uploader(
        "Upload Customer Dataset",
        type=["csv"]
    )

    if uploaded_file is not None:
        try:
            df = pd.read_csv(uploaded_file)

            df.columns = df.columns.str.strip().str.lower()

            df = df.replace(
                r"^\s*$", np.nan, regex=True
            )

            if df.empty:
                st.error("The uploaded dataset is empty.")

            else:
                st.success("Dataset uploaded successfully!")

                st.subheader("Dataset Overview")

                missing_values = df.isnull().sum()

                missing_columns_report = missing_values[
                    missing_values > 0
                ]

                duplicate_records = df.duplicated().sum()

                unknown_values = df.apply(
                    lambda column: column.astype("string")
                    .str.strip()
                    .str.lower()
                    .eq("unknown")
                    .sum()
                )

                c1, c2, c3, c4 = st.columns(4)

                c1.metric("Total Data Points", len(df))
                c2.metric("Total Columns", df.shape[1])
                c3.metric("Missing Values", int(missing_values.sum()))
                c4.metric("Duplicate Records", int(duplicate_records))

                c1, c2, c3, c4 = st.columns(4)

                c1.metric(
                    "Columns With Missing Values",
                    len(missing_columns_report)
                )

                c2.metric(
                    "Numerical Columns",
                    len(df.select_dtypes(include=np.number).columns)
                )

                c3.metric(
                    "Non-Numerical Columns",
                    len(df.select_dtypes(exclude=np.number).columns)
                )

                c4.metric(
                    "Unknown Values",
                    int(unknown_values.sum())
                )

                st.divider()

                st.subheader("Dataset Preview")

                preview_rows = st.slider(
                    "Number of Rows to Display",
                    min_value=5,
                    max_value=100,
                    value=10
                )

                st.dataframe(
                    df.head(preview_rows),
                    hide_index=True
                )

                st.divider()

                st.subheader("Column Information")

                column_info = pd.DataFrame({
                    "Column": df.columns,
                    "Data Type": df.dtypes.astype(str).values,
                    "Non-Null Values": df.notnull().sum().values,
                    "Missing Values": missing_values.values,
                    "Unknown Values": unknown_values.values,
                    "Unique Values": df.nunique().values,
                    "Missing Percentage": (
                        missing_values.values / len(df) * 100
                    ).round(2)
                })

                st.dataframe(column_info, hide_index=True)

                st.download_button(
                    label="Download Dataset Analysis",
                    data=column_info.to_csv(index=False).encode("utf-8"),
                    file_name="dataset_analysis.csv",
                    mime="text/csv",
                    on_click="ignore"
                )

                st.divider()

                st.subheader("Missing Value Analysis")

                if missing_columns_report.empty:
                    st.success("No missing values found in the dataset.")

                else:
                    st.warning(
                        f"{len(missing_columns_report)} columns "
                        "contain missing values."
                    )

                    missing_df = pd.DataFrame({
                        "Column": missing_columns_report.index,
                        "Missing Values": missing_columns_report.values,
                        "Missing Percentage": (
                            missing_columns_report.values
                            / len(df) * 100
                        ).round(2)
                    })

                    missing_df = missing_df.sort_values(
                        by="Missing Values",
                        ascending=False
                    )

                    st.dataframe(missing_df, hide_index=True)

                    fig, ax = plt.subplots(figsize=(10, 5))

                    sns.barplot(
                        data=missing_df,
                        x="Missing Values",
                        y="Column",
                        color="steelblue",
                        ax=ax
                    )

                    ax.set_title("Missing Values by Column")
                    ax.set_xlabel("Number of Missing Values")
                    ax.set_ylabel("Columns")

                    plt.tight_layout()
                    st.pyplot(fig)
                    plt.close(fig)

                st.divider()

                st.subheader("Unknown Value Analysis")

                unknown_report = unknown_values[
                    unknown_values > 0
                ]

                if unknown_report.empty:
                    st.success("No unknown values found.")

                else:
                    unknown_df = pd.DataFrame({
                        "Column": unknown_report.index,
                        "Unknown Values": unknown_report.values,
                        "Unknown Percentage": (
                            unknown_report.values
                            / len(df) * 100
                        ).round(2)
                    })

                    st.dataframe(unknown_df, hide_index=True)

                    st.bar_chart(
                        unknown_df.set_index("Column")["Unknown Values"]
                    )

                    st.info(
                        "Unknown values are recorded categories "
                        "and are different from missing values."
                    )

                st.divider()

                st.subheader("Duplicate Record Analysis")

                if duplicate_records == 0:
                    st.success("No duplicate records found.")

                else:
                    st.warning(
                        f"{duplicate_records} duplicate records found."
                    )

                    with st.expander("View Duplicate Records"):
                        st.dataframe(
                            df[df.duplicated()],
                            hide_index=True
                        )

                    st.caption(
                        "Duplicate records are reported but are not "
                        "automatically removed."
                    )

                st.divider()

                st.subheader("Numerical and Categorical Columns")

                numerical_features = df.select_dtypes(
                    include=np.number
                ).columns.tolist()

                categorical_features = df.select_dtypes(
                    exclude=np.number
                ).columns.tolist()

                col1, col2 = st.columns(2)

                with col1:
                    st.write("**Numerical Columns**")
                    st.write(numerical_features)

                with col2:
                    st.write("**Non-Numerical Columns**")
                    st.write(categorical_features)

                st.divider()

                st.subheader("Statistical Summary")

                if numerical_features:
                    st.dataframe(
                        df[numerical_features].describe().round(2)
                    )

                else:
                    st.info("No numerical columns available.")

                st.divider()

                st.subheader("Dataset Visualization")

                selected_column = st.selectbox(
                    "Select a Column to Visualize",
                    df.columns.tolist()
                )

                if df[selected_column].notna().sum() == 0:
                    st.info("This column contains no non-missing values.")

                elif selected_column in numerical_features:
                    fig, ax = plt.subplots(figsize=(10, 4))

                    sns.histplot(
                        df[selected_column].dropna(),
                        bins=30,
                        color="steelblue",
                        ax=ax
                    )

                    ax.set_title(
                        f"Distribution of {selected_column}"
                    )

                    plt.tight_layout()
                    st.pyplot(fig)
                    plt.close(fig)

                else:
                    category_counts = (
                        df[selected_column]
                        .value_counts()
                        .head(20)
                    )

                    st.bar_chart(category_counts)

                st.divider()

                st.subheader("Bulk Subscription Prediction")

                missing_columns = [
                    column for column in required_columns
                    if column not in df.columns
                ]

                if missing_columns:
                    st.error(
                        f"Missing required columns: "
                        f"{', '.join(missing_columns)}"
                    )

                else:
                    required_missing = (
                        df[required_columns].isnull().sum()
                    )

                    required_missing = required_missing[
                        required_missing > 0
                    ]

                    if not required_missing.empty:
                        st.warning(
                            "Required customer features contain missing values. "
                            "Please correct them before generating predictions."
                        )

                        st.dataframe(
                            required_missing.rename(
                                "Missing Values"
                            ).to_frame()
                        )

                    elif st.button(
                        "Predict All Customers",
                        type="primary"
                    ):
                        with st.spinner("Predicting customer subscriptions..."):
                            customer_data = prepare_customer_data(df)

                            probabilities, predictions = predict_customers(
                                customer_data
                            )

                            results = df.copy()

                            results["Subscription_Score"] = (
                                probabilities * 100
                            ).round(2)

                            results["Non_Subscription_Score"] = (
                                (1 - probabilities) * 100
                            ).round(2)

                            results["Prediction"] = np.where(
                                predictions == 1,
                                "Likely to Subscribe",
                                "Unlikely to Subscribe"
                            )

                            results = results.sort_values(
                                by="Subscription_Score",
                                ascending=False
                            ).reset_index(drop=True)

                        st.success(
                            "Predictions completed successfully!"
                        )

                        col1, col2, col3, col4 = st.columns(4)

                        col1.metric(
                            "Total Customers",
                            len(results)
                        )

                        col2.metric(
                            "Likely to Subscribe",
                            int(predictions.sum())
                        )

                        col3.metric(
                            "Unlikely to Subscribe",
                            int(len(predictions) - predictions.sum())
                        )

                        col4.metric(
                            "Predicted Subscription Rate",
                            f"{predictions.mean():.2%}"
                        )

                        st.subheader("Prediction Distribution")

                        prediction_counts = (
                            results["Prediction"].value_counts()
                        )

                        st.bar_chart(prediction_counts)

                        fig, ax = plt.subplots(figsize=(6, 6))

                        ax.pie(
                            prediction_counts.values,
                            labels=prediction_counts.index,
                            autopct="%1.1f%%",
                            colors=["#2563eb", "#64748b"][
                                :len(prediction_counts)
                            ],
                            startangle=90
                        )

                        ax.set_title("Customer Prediction Distribution")

                        st.pyplot(fig)
                        plt.close(fig)

                        st.subheader("Subscription Score Distribution")

                        fig, ax = plt.subplots(figsize=(10, 4))

                        sns.histplot(
                            results["Subscription_Score"],
                            bins=30,
                            color="steelblue",
                            ax=ax
                        )

                        ax.axvline(
                            threshold * 100,
                            color="red",
                            linestyle="--",
                            label="Decision Threshold"
                        )

                        ax.legend()
                        ax.set_xlabel("Subscription Score (%)")

                        st.pyplot(fig)
                        plt.close(fig)

                        st.subheader("Prediction Results")

                        st.dataframe(results, hide_index=True)

                        st.download_button(
                            label="Download Prediction Results",
                            data=results.to_csv(
                                index=False
                            ).encode("utf-8"),
                            file_name="customer_predictions.csv",
                            mime="text/csv",
                            on_click="ignore"
                        )

                        st.caption(
                            "Scores are model outputs, not calibrated "
                            "subscription probabilities."
                        )

        except pd.errors.EmptyDataError:
            st.error("The uploaded CSV file is empty.")

        except Exception as e:
            st.error(f"Unable to process dataset: {e}")

elif page == "Model Performance":
    st.header("Model Performance Dashboard")

    metrics_path = BASE_DIR / "metrics.joblib"

    if not metrics_path.exists():
        st.error(
            "metrics.joblib was not found. "
            "Save the evaluation metrics from Model_Training.ipynb."
        )

    else:
        try:
            metrics = joblib.load(metrics_path)

            st.write(
                "Evaluation of the optimized Random Forest model"
            )

            c1, c2, c3, c4 = st.columns(4)

            c1.metric("Accuracy", f"{metrics['accuracy']:.2%}")
            c2.metric("Precision", f"{metrics['precision']:.2%}")
            c3.metric("Recall", f"{metrics['recall']:.2%}")
            c4.metric("F1-score", f"{metrics['f1']:.2%}")

            st.metric(
                "Optimized Threshold",
                f"{metrics['threshold']:.2f}"
            )

            st.divider()

            st.subheader("Threshold Performance Comparison")

            comparison = pd.DataFrame({
                "Default Threshold": metrics["default_metrics"],
                "Optimized Threshold": {
                    "Accuracy": metrics["accuracy"],
                    "Precision": metrics["precision"],
                    "Recall": metrics["recall"],
                    "F1-score": metrics["f1"]
                }
            })

            st.bar_chart(comparison)

            st.dataframe(
                comparison.style.format("{:.2%}")
            )

            st.divider()

            st.subheader("Confusion Matrix")

            fig, ax = plt.subplots(figsize=(7, 4))

            sns.heatmap(
                metrics["confusion_matrix"],
                annot=True,
                fmt="d",
                cmap="Blues",
                xticklabels=["Not Subscribe", "Subscribe"],
                yticklabels=["Not Subscribe", "Subscribe"],
                ax=ax
            )

            ax.set_xlabel("Predicted Values")
            ax.set_ylabel("Actual Values")

            plt.tight_layout()
            st.pyplot(fig)
            plt.close(fig)

            tn, fp, fn, tp = np.asarray(
                metrics["confusion_matrix"]
            ).ravel()

            c1, c2, c3, c4 = st.columns(4)

            c1.metric("True Positives", int(tp))
            c2.metric("True Negatives", int(tn))
            c3.metric("False Positives", int(fp))
            c4.metric("False Negatives", int(fn))

            st.divider()

            st.subheader("Understanding the Metrics")

            st.write(
                "**Accuracy:** Overall correct predictions."
            )

            st.write(
                "**Precision:** How many predicted subscribers "
                "actually subscribed."
            )

            st.write(
                "**Recall:** How many actual subscribers "
                "the model identified."
            )

            st.write(
                "**F1-score:** Balance between precision and recall."
            )

            st.caption(
                "Results are based on the existing test dataset, "
                "which was also used in earlier experiments."
            )

        except Exception as e:
            st.error(f"Unable to display model metrics: {e}")

elif page == "Feature Importance":
    st.header("Feature Importance Analysis")

    st.write(
        "Identify the features that influence "
        "customer subscription predictions."
    )

    feature_names = preprocessor.get_feature_names_out()

    feature_importance = pd.DataFrame({
        "Feature": feature_names,
        "Importance": model.feature_importances_
    })

    feature_importance["Feature"] = (
        feature_importance["Feature"]
        .str.replace("num__", "", regex=False)
        .str.replace("cat__", "", regex=False)
    )

    feature_importance = feature_importance.sort_values(
        by="Importance",
        ascending=False
    ).reset_index(drop=True)

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Total Features",
        len(feature_importance)
    )

    col2.metric(
        "Most Important Feature",
        feature_importance.iloc[0]["Feature"]
    )

    col3.metric(
        "Highest Importance",
        f"{feature_importance.iloc[0]['Importance']:.2%}"
    )

    st.divider()

    top_n = st.slider(
        "Number of Features to Display",
        min_value=5,
        max_value=len(feature_importance),
        value=10
    )

    fig, ax = plt.subplots(
        figsize=(10, top_n * 0.4 + 1)
    )

    sns.barplot(
        data=feature_importance.head(top_n),
        x="Importance",
        y="Feature",
        color="steelblue",
        ax=ax
    )

    ax.set_title("Random Forest Feature Importance")
    ax.set_xlabel("Importance Score")
    ax.set_ylabel("Customer Features")

    plt.tight_layout()
    st.pyplot(fig)
    plt.close(fig)

    st.subheader("Feature Importance Table")

    st.dataframe(
        feature_importance.style.format({
            "Importance": "{:.2%}"
        }),
        hide_index=True
    )

    st.download_button(
        label="Download Feature Importance",
        data=feature_importance.to_csv(index=False),
        file_name="feature_importance.csv",
        mime="text/csv",
        on_click="ignore"
    )

    st.info(
        "Feature importance describes how much each feature "
        "contributes to the model's impurity reduction. "
        "It does not establish cause and effect."
    )

elif page == "About Project":
    st.header("About This Project")

    st.subheader("Project Overview")

    st.write("""
    Bank Marketing Intelligence System is an end-to-end Machine Learning
    application designed to predict customer term deposit subscription
    interest before the current marketing campaign contact.
    """)

    st.subheader("Dataset Information")

    c1, c2, c3 = st.columns(3)

    c1.metric("Original Records", "45,211")
    c2.metric("Original Columns", 17)
    c3.metric("Problem Type", "Classification")

    st.write("Dataset: UCI Bank Marketing Dataset")
    st.write("Target Variable: y")
    st.write("Algorithm: Random Forest Classifier")

    st.link_button(
        "View Original Dataset",
        "https://archive.ics.uci.edu/dataset/222/bank+marketing"
    )

    st.divider()

    st.subheader("Machine Learning Workflow")

    workflow = [
        "Data Collection",
        "Exploratory Data Analysis",
        "Data Cleaning",
        "Data Leakage Removal",
        "Feature Engineering",
        "Data Preprocessing",
        "Model Comparison",
        "Hyperparameter Tuning",
        "Class Imbalance Handling",
        "Overfitting Reduction",
        "Threshold Tuning",
        "Model Evaluation",
        "Feature Importance",
        "Streamlit Application Development",
        "Dataset Analysis and Bulk Prediction"
    ]

    for i, step in enumerate(workflow, 1):
        st.write(f"{i}. {step}")

    st.divider()

    st.subheader("Challenges and Solutions")

    challenges = pd.DataFrame({
        "Challenge": [
            "Class Imbalance",
            "Data Leakage",
            "Overfitting",
            "Categorical Features",
            "Low Recall",
            "Decision Threshold",
            "Missing Values",
            "Duplicate Records"
        ],
        "Solution": [
            "Balanced Class Weights",
            "Removed unavailable campaign features",
            "Restricted Random Forest complexity",
            "OneHotEncoder",
            "Class Weight Adjustment",
            "Validation-based Threshold Tuning",
            "Missing Value Detection and Input Validation",
            "Duplicate Record Detection"
        ]
    })

    st.dataframe(challenges, hide_index=True)

    st.divider()

    st.subheader("Technologies Used")

    st.markdown("""
    - Python
    - Pandas
    - NumPy
    - Scikit-learn
    - Matplotlib
    - Seaborn
    - Joblib
    - Streamlit
    - VS Code
    """)

    st.subheader("Model Limitations")

    st.write("""
    The dataset contains historical marketing information.
    Model performance may change when applied to new customers.
    Subscription scores are not calibrated real-world probabilities.
    The existing test dataset was used in earlier experiments.
    Independent evaluation is recommended before production use.
    This application is an educational marketing prediction system,
    not a credit approval or lending decision system.
    """)

    st.divider()

    st.subheader("Developer")

    st.write("**Jafar Shaik**")
    st.write("B.Tech - Computer Science and Engineering (AI & ML)")
    st.write("Machine Learning Project")

st.markdown("""
<hr>
<div style="text-align:center; padding:20px; color:#94a3b8;">
    <h4>Bank Marketing Intelligence System</h4>
    <p>Machine Learning | Data Science | Predictive Analytics</p>
    <p>Developed by Jafar Shaik</p>
    <p>B.Tech - CSE (AI & ML)</p>
</div>
""", unsafe_allow_html=True)