import pandas as pd
import numpy as np
import streamlit as st
import plotly.express as px
import pickle
from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)

from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import (
    RandomForestClassifier,
    GradientBoostingClassifier,
    AdaBoostClassifier,
    ExtraTreesClassifier
)
from sklearn.linear_model import LogisticRegression, RidgeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import LinearSVC
from sklearn.naive_bayes import GaussianNB


# ---------------------------------------------------------
# Page Configuration
# ---------------------------------------------------------
st.set_page_config(
    page_title="Weather Classification App",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.title("Weather Classification App")


# ---------------------------------------------------------
# Data Collection
# Keep the CSV file in the same folder as this Python file,
# OR use the full path below.
# ---------------------------------------------------------
base_folder = Path(
    r"C:\Users\admin\Desktop\Tops Technology\Machine Learning\data set\0 Projects\0 Final Projects\Project 2 - Classification Problem - Weather\weather_classification_data.csv"
)

# If the full path is not available, check the Python file's folder.
if not base_folder.exists():
    local_folder = Path(__file__).resolve().parent
    possible_files = [
        local_folder / "weather_classification_data.csv",
        local_folder / "weather_classification_data(1).csv",
        local_folder / "weather_classification_data(2).csv"
    ]

    dataset_path = next(
        (file for file in possible_files if file.exists()),
        None
    )
else:
    dataset_path = base_folder

if dataset_path is None:
    st.error(
        "Dataset file not found. Please check the CSV path or keep "
        "'weather_classification_data.csv' in the same folder as this Python file."
    )
    st.stop()

df_original = pd.read_csv(dataset_path)


# ---------------------------------------------------------
# Data Cleaning
# ---------------------------------------------------------
df = df_original.copy()

# Remove extra spaces from column names
df.columns = df.columns.str.strip()

# Remove extra spaces from text values
for column in df.select_dtypes(include="object").columns:
    df[column] = df[column].str.strip()

# Convert blank text values into missing values
df.replace(r"^\s*$", np.nan, regex=True, inplace=True)

# Remove duplicate rows
duplicate_count = df.duplicated().sum()
df.drop_duplicates(inplace=True)

target_column = "Weather Type"

if target_column not in df.columns:
    st.error("Target column 'Weather Type' not found in the dataset.")
    st.stop()

# Remove rows where target is missing
df.dropna(subset=[target_column], inplace=True)

# Fill missing numerical values with median
num_col = df.drop(columns=[target_column]).select_dtypes(
    include=np.number
).columns.tolist()

for column in num_col:
    df[column] = df[column].fillna(df[column].median())

# Fill missing categorical values with mode
cat_col = df.drop(columns=[target_column]).select_dtypes(
    exclude=np.number
).columns.tolist()

for column in cat_col:
    if df[column].isnull().sum() > 0:
        df[column] = df[column].fillna(df[column].mode()[0])

# Target labels
class_labels = sorted(df[target_column].unique().tolist())

if len(class_labels) < 2:
    st.error("The target column must contain at least two classes.")
    st.stop()

feature_columns = [column for column in df.columns if column != target_column]


# ---------------------------------------------------------
# Sidebar: Navigation ONLY
# ---------------------------------------------------------
st.sidebar.header("Navigation")

if "active_section" not in st.session_state:
    st.session_state.active_section = "Data Collection"

if st.sidebar.button("Data Collection", use_container_width=True):
    st.session_state.active_section = "Data Collection"

if st.sidebar.button("Data Cleaning", use_container_width=True):
    st.session_state.active_section = "Data Cleaning"

if st.sidebar.button("EDA - Exploratory Data Analysis", use_container_width=True):
    st.session_state.active_section = "EDA"

if st.sidebar.button("Train-Test Split", use_container_width=True):
    st.session_state.active_section = "Train-Test Split"

if st.sidebar.button("Model Training - 10 Models", use_container_width=True):
    st.session_state.active_section = "Model Training"

if st.sidebar.button("Best Model", use_container_width=True):
    st.session_state.active_section = "Best Model"

if st.sidebar.button("Prediction", use_container_width=True):
    st.session_state.active_section = "Prediction"

active_section = st.session_state.active_section


# ---------------------------------------------------------
# Model List
# These are classification models for Weather Type.
# ---------------------------------------------------------
model_list = [
    "Decision Tree Classifier",
    "Random Forest Classifier",
    "Gradient Boosting Classifier",
    "Logistic Regression",
    "Ridge Classifier",
    "K-Nearest Neighbors Classifier",
    "AdaBoost Classifier",
    "Support Vector Machine",
    "Gaussian Naive Bayes",
    "Extra Trees Classifier"
]


# ---------------------------------------------------------
# Main Screen: Section-specific Settings
# ---------------------------------------------------------
test_size = st.session_state.get("test_size", 0.2)
random_state = st.session_state.get("random_state", 42)

analysis_type = None
col_name = None
col1_name = None
multi_columns = None

if active_section == "Train-Test Split":
    st.header("Train-Test Split Settings")

    test_size = st.slider(
        "Select Test Size",
        min_value=0.1,
        max_value=0.5,
        value=float(test_size),
        step=0.1,
        key="test_size"
    )

    random_state = st.number_input(
        "Select Random State",
        min_value=0,
        max_value=1000,
        value=int(random_state),
        step=1,
        key="random_state"
    )

elif active_section == "EDA":
    st.header("EDA - Exploratory Data Analysis")

    analysis_type = st.selectbox(
        "Select a feature for analysis",
        [
            "Univariate Analysis",
            "Bivariate Analysis",
            "Multivariate Analysis"
        ],
        key="eda_analysis_type"
    )

    if analysis_type == "Univariate Analysis":
        col_name = st.selectbox(
            "Select the column for Univariate Analysis",
            df.columns.tolist(),
            key="eda_univariate_column"
        )

    elif analysis_type == "Bivariate Analysis":
        col1_name = st.selectbox(
            "Select a feature for comparison with Weather Type",
            feature_columns,
            key="eda_bivariate_column"
        )

    elif analysis_type == "Multivariate Analysis":
        default_columns = num_col[:min(4, len(num_col))]
        multi_columns = st.multiselect(
            "Select numerical columns for Multivariate Analysis",
            num_col,
            default=default_columns,
            key="eda_multivariate_columns"
        )


# ---------------------------------------------------------
# Train-Test Split
# ---------------------------------------------------------
x = df[feature_columns].copy()
y = df[target_column].copy()

x_train, x_test, y_train, y_test = train_test_split(
    x,
    y,
    test_size=test_size,
    random_state=int(random_state),
    stratify=y
)


# ---------------------------------------------------------
# Data Preprocessing
# Encoding: One-Hot Encoding using get_dummies
# Scaling: StandardScaler on numerical columns
# ---------------------------------------------------------
x_train_encoded = pd.get_dummies(x_train)
x_test_encoded = pd.get_dummies(x_test)

# Keep the same columns in training and testing data
x_test_encoded = x_test_encoded.reindex(
    columns=x_train_encoded.columns,
    fill_value=0
)

# Store the encoded column names for prediction
encoded_columns = x_train_encoded.columns.tolist()

# Scaling numerical columns
scaler = StandardScaler()

x_train_processed = x_train_encoded.copy()
x_test_processed = x_test_encoded.copy()

if num_col:
    x_train_processed[num_col] = scaler.fit_transform(
        x_train_encoded[num_col]
    )

    x_test_processed[num_col] = scaler.transform(
        x_test_encoded[num_col]
    )

# Convert all model input columns to numeric values
x_train_processed = x_train_processed.astype(float)
x_test_processed = x_test_processed.astype(float)


# ---------------------------------------------------------
# Model Creation
# ---------------------------------------------------------
def create_models():
    return {
        "Decision Tree Classifier": DecisionTreeClassifier(
            random_state=int(random_state)
        ),

        "Random Forest Classifier": RandomForestClassifier(
            n_estimators=100,
            random_state=int(random_state),
            n_jobs=-1
        ),

        "Gradient Boosting Classifier": GradientBoostingClassifier(
            random_state=int(random_state)
        ),

        "Logistic Regression": LogisticRegression(
            max_iter=3000,
            random_state=int(random_state)
        ),

        "Ridge Classifier": RidgeClassifier(),

        "K-Nearest Neighbors Classifier": KNeighborsClassifier(
            n_neighbors=5
        ),

        "AdaBoost Classifier": AdaBoostClassifier(
            random_state=int(random_state)
        ),

        "Support Vector Machine": LinearSVC(
            max_iter=5000,
            random_state=int(random_state)
        ),

        "Gaussian Naive Bayes": GaussianNB(),

        "Extra Trees Classifier": ExtraTreesClassifier(
            n_estimators=100,
            random_state=int(random_state),
            n_jobs=-1
        )
    }


# ---------------------------------------------------------
# Model Evaluation
# ---------------------------------------------------------
def evaluate_model(model, x_test_data, y_test_data):
    y_pred = model.predict(x_test_data)

    return {
        "Accuracy": accuracy_score(y_test_data, y_pred),
        "Precision": precision_score(
            y_test_data, y_pred, average="weighted", zero_division=0
        ),
        "Recall": recall_score(
            y_test_data, y_pred, average="weighted", zero_division=0
        ),
        "F1 Score": f1_score(
            y_test_data, y_pred, average="weighted", zero_division=0
        )
    }


# ---------------------------------------------------------
# Model Download
# Download includes model and required preprocessing objects.
# ---------------------------------------------------------
def download_model(model, model_name, file_name, button_label):
    model_package = {
        "model": model,
        "model_name": model_name,
        "scaler": scaler,
        "numeric_columns": num_col,
        "feature_columns": feature_columns,
        "encoded_columns": encoded_columns,
        "target_column": target_column,
        "class_labels": class_labels
    }

    model_bytes = pickle.dumps(model_package)

    st.download_button(
        label=button_label,
        data=model_bytes,
        file_name=file_name,
        mime="application/octet-stream"
    )


# ---------------------------------------------------------
# Data Collection
# ---------------------------------------------------------
if active_section == "Data Collection":
    st.header("Data Collection")

    col1, col2, col3 = st.columns(3)
    col1.metric("Total Records", f"{df_original.shape[0]:,}")
    col2.metric("Total Columns", df_original.shape[1])
    col3.metric("Target Column", target_column)

    st.subheader("Dataset Path")
    st.write(str(dataset_path))

    st.subheader("Dataset Preview")
    st.dataframe(df_original.head(), use_container_width=True)

    st.subheader("Dataset Columns")
    st.write(df_original.columns.tolist())

    st.subheader("Target Distribution")
    target_chart = px.pie(
        df,
        names=target_column,
        title="Weather Type Distribution"
    )
    st.plotly_chart(target_chart, use_container_width=True)


# ---------------------------------------------------------
# Data Cleaning
# ---------------------------------------------------------
elif active_section == "Data Cleaning":
    st.header("Data Cleaning")

    col1, col2, col3 = st.columns(3)
    col1.metric("Original Rows", f"{df_original.shape[0]:,}")
    col2.metric("Cleaned Rows", f"{df.shape[0]:,}")
    col3.metric("Duplicates Removed", int(duplicate_count))

    st.subheader("Missing Values Before Cleaning")
    missing_before = df_original.isnull().sum().reset_index()
    missing_before.columns = ["Column", "Missing Values"]
    st.dataframe(missing_before, use_container_width=True)

    st.subheader("Missing Values After Cleaning")
    missing_after = df.isnull().sum().reset_index()
    missing_after.columns = ["Column", "Missing Values"]
    st.dataframe(missing_after, use_container_width=True)

    st.subheader("Cleaning Steps")
    st.write("1. Removed extra spaces from column names and text values.")
    st.write("2. Converted blank text values into missing values.")
    st.write("3. Removed duplicate rows.")
    st.write("4. Removed rows where the target value was missing.")
    st.write("5. Filled numerical missing values using the median.")
    st.write("6. Filled categorical missing values using the mode.")

    st.subheader("Cleaned Dataset Preview")
    st.dataframe(df.head(), use_container_width=True)


# ---------------------------------------------------------
# EDA - Exploratory Data Analysis
# ---------------------------------------------------------
elif active_section == "EDA":
    col1, col2 = st.columns(2)

    if analysis_type == "Univariate Analysis":
        if col_name in num_col:
            chart1 = px.histogram(
                df,
                x=col_name,
                title=f"Distribution of {col_name}"
            )
            col1.plotly_chart(chart1, use_container_width=True)

            chart2 = px.box(
                df,
                y=col_name,
                title=f"Box Plot of {col_name}"
            )
            col2.plotly_chart(chart2, use_container_width=True)

        elif col_name in cat_col or col_name == target_column:
            count_df = df[col_name].value_counts().reset_index()
            count_df.columns = [col_name, "Count"]

            chart1 = px.bar(
                count_df,
                x=col_name,
                y="Count",
                title=f"Count of {col_name}"
            )
            col1.plotly_chart(chart1, use_container_width=True)

            chart2 = px.pie(
                count_df,
                names=col_name,
                values="Count",
                title=f"Distribution of {col_name}"
            )
            col2.plotly_chart(chart2, use_container_width=True)

    elif analysis_type == "Bivariate Analysis":
        if col1_name in num_col:
            chart1 = px.box(
                df,
                x=target_column,
                y=col1_name,
                color=target_column,
                title=f"{col1_name} by Weather Type"
            )
            col1.plotly_chart(chart1, use_container_width=True)

            chart2 = px.histogram(
                df,
                x=col1_name,
                color=target_column,
                barmode="overlay",
                title=f"Distribution of {col1_name} by Weather Type"
            )
            col2.plotly_chart(chart2, use_container_width=True)

        else:
            count_df = (
                df.groupby([col1_name, target_column])
                .size()
                .reset_index(name="Count")
            )

            chart1 = px.bar(
                count_df,
                x=col1_name,
                y="Count",
                color=target_column,
                barmode="group",
                title=f"{col1_name} vs Weather Type"
            )
            col1.plotly_chart(chart1, use_container_width=True)

            chart2 = px.sunburst(
                count_df,
                path=[col1_name, target_column],
                values="Count",
                title=f"{col1_name} and Weather Type"
            )
            col2.plotly_chart(chart2, use_container_width=True)

    elif analysis_type == "Multivariate Analysis":
        if len(multi_columns) >= 2:
            chart1 = px.scatter_matrix(
                df,
                dimensions=multi_columns,
                color=target_column,
                title="Weather Features Scatter Matrix"
            )
            st.plotly_chart(chart1, use_container_width=True)
        else:
            st.info("Please select at least two numerical columns.")


# ---------------------------------------------------------
# Train-Test Split Summary
# ---------------------------------------------------------
elif active_section == "Train-Test Split":
    st.subheader("Train-Test Split Summary")

    st.write(f"X Train Shape: {x_train.shape}")
    st.write(f"X Test Shape: {x_test.shape}")
    st.write(f"Y Train Shape: {y_train.shape}")
    st.write(f"Y Test Shape: {y_test.shape}")

    st.subheader("Encoding and Scaling")
    st.write("Categorical Columns:", cat_col)
    st.write("Numerical Columns:", num_col)
    st.write("Encoded Training Shape:", x_train_encoded.shape)
    st.write("Encoded Testing Shape:", x_test_encoded.shape)

    st.success(
        "One-Hot Encoding and Standard Scaling completed. "
        "The scaler was fitted on training data only."
    )


# ---------------------------------------------------------
# Model Training: 10 Models
# ---------------------------------------------------------
elif active_section == "Model Training":
    st.header("Train 10 Classification Models")

    st.write("Click the button below to train and compare all 10 models.")

    if st.button("Train All 10 Models"):
        all_models = create_models()
        trained_models = {}
        result_list = []

        progress = st.progress(0)
        status = st.empty()

        for index, (name, model) in enumerate(all_models.items()):
            status.write(f"Training: {name}")

            model.fit(x_train_processed, y_train)
            trained_models[name] = model

            scores = evaluate_model(
                model,
                x_test_processed,
                y_test
            )
            scores["Model"] = name
            result_list.append(scores)

            progress.progress((index + 1) / len(all_models))

        results_df = pd.DataFrame(result_list)
        results_df = results_df.sort_values(
            "F1 Score",
            ascending=False
        ).reset_index(drop=True)

        st.session_state.trained_models = trained_models
        st.session_state.model_results = results_df
        st.session_state.trained_test_size = test_size
        st.session_state.trained_random_state = int(random_state)

        st.success("All 10 models trained successfully!")
        status.empty()

    if "model_results" in st.session_state:
        st.subheader("Model Performance Comparison")
        st.dataframe(
            st.session_state.model_results,
            use_container_width=True
        )

        st.subheader("Model Performance Chart")
        chart = px.bar(
            st.session_state.model_results,
            x="Model",
            y="F1 Score",
            title="F1 Score Comparison",
            text_auto=".3f"
        )
        st.plotly_chart(chart, use_container_width=True)

        st.subheader("Download Specific Model")
        download_choice = st.selectbox(
            "Select a model to download",
            list(st.session_state.trained_models.keys()),
            key="download_weather_model"
        )

        download_model(
            st.session_state.trained_models[download_choice],
            download_choice,
            download_choice.lower().replace(" ", "_") + ".pkl",
            "Download Selected Model"
        )

    else:
        st.info("Click 'Train All 10 Models' to train the models.")


# ---------------------------------------------------------
# Best Model
# ---------------------------------------------------------
elif active_section == "Best Model":
    st.header("Best Model Selection")

    if "model_results" in st.session_state:
        results_df = st.session_state.model_results.copy()

        best_model_name = results_df.iloc[0]["Model"]
        best_model = st.session_state.trained_models[best_model_name]
        best_result = results_df.iloc[0]

        st.subheader("Model Comparison")
        st.dataframe(results_df, use_container_width=True)

        st.success(f"Best Model: {best_model_name}")

        col1, col2, col3, col4 = st.columns(4)
        col1.metric("Accuracy", f"{best_result['Accuracy']:.4f}")
        col2.metric("Precision", f"{best_result['Precision']:.4f}")
        col3.metric("Recall", f"{best_result['Recall']:.4f}")
        col4.metric("F1 Score", f"{best_result['F1 Score']:.4f}")

        st.session_state.best_model = best_model
        st.session_state.best_model_name = best_model_name

        download_model(
            best_model,
            best_model_name,
            "weather_best_model.pkl",
            "Download Best Model"
        )

        y_pred = best_model.predict(x_test_processed)

        st.subheader("Confusion Matrix")
        cm = confusion_matrix(
            y_test,
            y_pred,
            labels=class_labels
        )

        cm_df = pd.DataFrame(
            cm,
            index=[f"Actual {label}" for label in class_labels],
            columns=[f"Predicted {label}" for label in class_labels]
        )
        st.dataframe(cm_df, use_container_width=True)

        st.subheader("Classification Report")
        report = classification_report(
            y_test,
            y_pred,
            labels=class_labels,
            zero_division=0
        )
        st.text(report)

        st.caption("Best model is selected using the highest weighted F1 Score.")

    else:
        st.info("First go to Model Training and train all 10 models.")


# ---------------------------------------------------------
# Prediction
# ---------------------------------------------------------
elif active_section == "Prediction":
    st.header("Weather Type Prediction")
    st.write("Enter weather details to predict the Weather Type.")

    if "best_model" not in st.session_state:
        st.warning("Please train all 10 models and select the Best Model first.")
    else:
        best_model = st.session_state.best_model
        best_model_name = st.session_state.best_model_name

        st.info(f"Prediction Model: {best_model_name}")

        with st.form("weather_prediction_form"):
            col1, col2, col3 = st.columns(3)

            input_values = {}

            with col1:
                for column in num_col[:3]:
                    minimum = float(df[column].min())
                    maximum = float(df[column].max())
                    default = float(df[column].median())

                    if minimum == maximum:
                        input_values[column] = st.number_input(
                            column,
                            value=default,
                            key=f"prediction_{column}"
                        )
                    else:
                        step_value = 1.0 if pd.api.types.is_integer_dtype(df[column]) else 0.1
                        input_values[column] = st.number_input(
                            column,
                            min_value=minimum,
                            max_value=maximum,
                            value=default,
                            step=step_value,
                            key=f"prediction_{column}"
                        )

                for column in cat_col[:1]:
                    input_values[column] = st.selectbox(
                        column,
                        sorted(df[column].unique().tolist()),
                        key=f"prediction_{column}"
                    )

            with col2:
                for column in num_col[3:5]:
                    minimum = float(df[column].min())
                    maximum = float(df[column].max())
                    default = float(df[column].median())

                    if minimum == maximum:
                        input_values[column] = st.number_input(
                            column,
                            value=default,
                            key=f"prediction_{column}"
                        )
                    else:
                        step_value = 1.0 if pd.api.types.is_integer_dtype(df[column]) else 0.1
                        input_values[column] = st.number_input(
                            column,
                            min_value=minimum,
                            max_value=maximum,
                            value=default,
                            step=step_value,
                            key=f"prediction_{column}"
                        )

                for column in cat_col[1:2]:
                    input_values[column] = st.selectbox(
                        column,
                        sorted(df[column].unique().tolist()),
                        key=f"prediction_{column}"
                    )

            with col3:
                for column in num_col[5:]:
                    minimum = float(df[column].min())
                    maximum = float(df[column].max())
                    default = float(df[column].median())

                    if minimum == maximum:
                        input_values[column] = st.number_input(
                            column,
                            value=default,
                            key=f"prediction_{column}"
                        )
                    else:
                        step_value = 1.0 if pd.api.types.is_integer_dtype(df[column]) else 0.1
                        input_values[column] = st.number_input(
                            column,
                            min_value=minimum,
                            max_value=maximum,
                            value=default,
                            step=step_value,
                            key=f"prediction_{column}"
                        )

                for column in cat_col[2:]:
                    input_values[column] = st.selectbox(
                        column,
                        sorted(df[column].unique().tolist()),
                        key=f"prediction_{column}"
                    )

            predict_button = st.form_submit_button("Predict Weather Type")

        if predict_button:
            input_df = pd.DataFrame([input_values])
            input_df = input_df[feature_columns]

            # Apply the same encoding used during model training
            input_encoded = pd.get_dummies(input_df)
            input_encoded = input_encoded.reindex(
                columns=encoded_columns,
                fill_value=0
            )

            # Apply the fitted scaler to numerical columns
            if num_col:
                input_encoded[num_col] = scaler.transform(
                    input_encoded[num_col]
                )

            input_encoded = input_encoded.astype(float)

            prediction = best_model.predict(input_encoded)[0]

            st.subheader("Prediction Result")
            st.success(f"Predicted Weather Type: {prediction}")

            if hasattr(best_model, "predict_proba"):
                probabilities = best_model.predict_proba(input_encoded)[0]

                probability_df = pd.DataFrame({
                    "Weather Type": best_model.classes_,
                    "Probability": probabilities
                }).sort_values(
                    "Probability",
                    ascending=False
                )

                st.subheader("Prediction Probabilities")
                st.dataframe(probability_df, use_container_width=True)

                probability_chart = px.bar(
                    probability_df,
                    x="Weather Type",
                    y="Probability",
                    title="Weather Type Prediction Probability",
                    text_auto=".3f"
                )
                st.plotly_chart(
                    probability_chart,
                    use_container_width=True
                )
            else:
                st.caption(
                    "Probability values are not available for this model. "
                    "The predicted class is displayed above."
                )
