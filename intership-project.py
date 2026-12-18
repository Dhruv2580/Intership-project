
import streamlit as st
import pandas as pd
import numpy as np
import os

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error

# ---------------- PAGE CONFIGURATION ----------------

st.set_page_config(
    page_title="House Price Prediction",
    page_icon="🏡",
    layout="wide"
)

# ---------------- CUSTOM CSS ----------------

st.markdown("""
<style>
.main {
    background-color: #f5f7fb;
}
h1 {
    color: #243b64;
    text-align: center;
}
.subtitle {
    text-align: center;
    color: #64748b;
    font-size: 17px;
}
div[data-testid="stMetric"] {
    background: white;
    padding: 18px;
    border-radius: 12px;
    border: 1px solid #e2e8f0;
}
.stButton>button {
    background-color: #2563eb;
    color: white;
    border-radius: 8px;
    height: 45px;
    width: 100%;
    font-weight: bold;
}
</style>
""", unsafe_allow_html=True)

# ---------------- LOAD DATASET ----------------

DATA_PATH = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    "house-data.csv"
)

@st.cache_resource
def train_model():

    df = pd.read_csv(DATA_PATH)

    # Remove records having invalid target prices
    df = df.dropna(subset=["price"])
    df = df[df["price"] > 0].copy()

    # Features selected from the dataset
    numeric_features = [
        "bedrooms",
        "bathrooms",
        "sqft_living",
        "sqft_lot",
        "floors",
        "waterfront",
        "view",
        "condition",
        "sqft_above",
        "sqft_basement",
        "yr_built",
        "yr_renovated"
    ]

    categorical_features = [
        "city",
        "statezip"
    ]

    features = numeric_features + categorical_features

    X = df[features]
    y = df["price"]

    # Preprocessing
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", "passthrough", numeric_features),
            ("cat", OneHotEncoder(handle_unknown="ignore"),
             categorical_features)
        ]
    )

    # Random Forest model
    model = Pipeline([
        ("preprocessor", preprocessor),
        ("regressor", RandomForestRegressor(
            n_estimators=250,
            max_depth=20,
            min_samples_leaf=2,
            random_state=42,
            n_jobs=-1
        ))
    ])

    # Split dataset
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    # Train model
    model.fit(X_train, y_train)

    # Evaluate model
    predictions = model.predict(X_test)

    r2 = r2_score(y_test, predictions)
    mae = mean_absolute_error(y_test, predictions)
    rmse = np.sqrt(mean_squared_error(y_test, predictions))

    return model, df, r2, mae, rmse


# ---------------- TRAINING ----------------

st.title("🏡 House Price Prediction System")

st.markdown(
    '<p class="subtitle">Machine Learning Based Real Estate Price Estimator</p>',
    unsafe_allow_html=True
)

try:
    with st.spinner("Training Machine Learning Model..."):
        model, df, r2, mae, rmse = train_model()

except Exception as e:
    st.error(f"Error loading dataset or training model: {e}")
    st.stop()

st.success("Machine Learning Model Successfully Trained!")

# ---------------- SIDEBAR ----------------

st.sidebar.title("🏠 Navigation")

page = st.sidebar.radio(
    "Select Page",
    [
        "Home",
        "Price Prediction",
        "Dataset Overview",
        "Model Performance"
    ]
)

st.sidebar.markdown("---")
st.sidebar.info(
    "Project: House Price Prediction\n\n"
    "Algorithm: Random Forest Regression\n\n"
    "Dataset: House Data CSV"
)

# ---------------- HOME PAGE ----------------

if page == "Home":

    st.subheader("Welcome to House Price Prediction")

    st.write(
        "This application predicts house prices using "
        "Machine Learning based on property details."
    )

    col1, col2, col3 = st.columns(3)

    col1.metric("Total Houses", f"{len(df):,}")
    col2.metric("Cities", df["city"].nunique())
    col3.metric("Model Accuracy (R²)", f"{r2 * 100:.2f}%")

    st.markdown("---")

    st.subheader("Project Features")

    c1, c2 = st.columns(2)

    with c1:
        st.info("🏡 House Price Prediction")
        st.info("📊 Dataset Visualization")

    with c2:
        st.info("🤖 Random Forest Algorithm")
        st.info("📈 Model Performance Analysis")

    st.markdown("---")
    st.caption("Developed using Python, Streamlit and Scikit-learn.")

# ---------------- PRICE PREDICTION PAGE ----------------

elif page == "Price Prediction":

    st.subheader("Enter House Details")

    st.write("Fill in the property information to predict its price.")

    with st.form("prediction_form"):

        st.markdown("### 🏠 Basic Property Details")

        c1, c2, c3 = st.columns(3)

        with c1:
            bedrooms = st.number_input(
                "Number of Bedrooms",
                min_value=0,
                max_value=9,
                value=3
            )

        with c2:
            bathrooms = st.number_input(
                "Number of Bathrooms",
                min_value=0.0,
                max_value=8.0,
                value=2.0,
                step=0.25
            )

        with c3:
            floors = st.number_input(
                "Number of Floors",
                min_value=1.0,
                max_value=4.0,
                value=1.0,
                step=0.5
            )

        st.markdown("### 📐 Area Details")

        c1, c2 = st.columns(2)

        with c1:
            sqft_living = st.number_input(
                "Living Area (sq. ft.)",
                min_value=300,
                max_value=14000,
                value=1800
            )

        with c2:
            sqft_lot = st.number_input(
                "Lot Area (sq. ft.)",
                min_value=500,
                max_value=1000000,
                value=5000
            )

        c1, c2 = st.columns(2)

        with c1:
            sqft_above = st.number_input(
                "Area Above Ground (sq. ft.)",
                min_value=0,
                max_value=14000,
                value=1500
            )

        with c2:
            sqft_basement = st.number_input(
                "Basement Area (sq. ft.)",
                min_value=0,
                max_value=5000,
                value=300
            )

        st.markdown("### 📍 Location Details")

        c1, c2 = st.columns(2)

        with c1:
            city = st.selectbox(
                "Select City",
                sorted(df["city"].dropna().unique())
            )

        with c2:
            zip_codes = sorted(
                df["statezip"].dropna().astype(str).unique()
            )

            statezip = st.selectbox(
                "Select ZIP Code",
                zip_codes
            )

        st.markdown("### 🔧 Additional Details")

        c1, c2, c3 = st.columns(3)

        with c1:
            waterfront = st.selectbox(
                "Waterfront",
                [0, 1],
                format_func=lambda x: "Yes" if x == 1 else "No"
            )

        with c2:
            view = st.selectbox(
                "View Rating",
                [0, 1, 2, 3, 4]
            )

        with c3:
            condition = st.selectbox(
                "House Condition",
                [1, 2, 3, 4, 5],
                index=2
            )

        c1, c2 = st.columns(2)

        with c1:
            yr_built = st.number_input(
                "Year Built",
                min_value=1900,
                max_value=2014,
                value=2000
            )

        with c2:
            yr_renovated = st.number_input(
                "Year Renovated (0 = Never)",
                min_value=0,
                max_value=2014,
                value=0
            )

        submit = st.form_submit_button(
            "🔍 Predict House Price"
        )

    if submit:

        if sqft_above + sqft_basement != sqft_living:
            st.warning(
                "Above-ground area + basement area should "
                "equal the total living area in this dataset."
            )

        else:
            input_data = pd.DataFrame([{
                "bedrooms": bedrooms,
                "bathrooms": bathrooms,
                "sqft_living": sqft_living,
                "sqft_lot": sqft_lot,
                "floors": floors,
                "waterfront": waterfront,
                "view": view,
                "condition": condition,
                "sqft_above": sqft_above,
                "sqft_basement": sqft_basement,
                "yr_built": yr_built,
                "yr_renovated": yr_renovated,
                "city": city,
                "statezip": statezip
            }])

            predicted_price = model.predict(input_data)[0]

            st.markdown("---")
            st.subheader("🎯 Predicted House Price")

            st.success(
                f"Estimated Property Value: ${predicted_price:,.2f}"
            )

            st.caption(
                "This is an estimated price generated by the "
                "trained Random Forest model."
            )

# ---------------- DATASET OVERVIEW ----------------

elif page == "Dataset Overview":

    st.subheader("📊 Dataset Overview")

    c1, c2, c3 = st.columns(3)

    c1.metric("Total Records", f"{len(df):,}")
    c2.metric("Total Columns", "18")
    c3.metric("Average Price", f"${df['price'].mean():,.0f}")

    st.markdown("---")

    st.subheader("Dataset Preview")

    st.dataframe(df.head(20), use_container_width=True)

    st.markdown("---")

    st.subheader("House Price Statistics")

    st.dataframe(
        df[["price", "bedrooms", "bathrooms",
            "sqft_living", "sqft_lot"]].describe(),
        use_container_width=True
    )

    st.subheader("Average House Price by City")

    city_prices = (
        df.groupby("city")["price"]
        .mean()
        .sort_values(ascending=False)
        .head(15)
    )

    st.bar_chart(city_prices)

# ---------------- MODEL PERFORMANCE ----------------

elif page == "Model Performance":

    st.subheader("🤖 Machine Learning Model Performance")

    c1, c2, c3 = st.columns(3)

    c1.metric("R² Score", f"{r2:.4f}")
    c2.metric("MAE", f"${mae:,.2f}")
    c3.metric("RMSE", f"${rmse:,.2f}")

    st.markdown("---")

    st.subheader("Model Information")

    st.write("**Algorithm:** Random Forest Regression")
    st.write("**Training Data:** 80%")
    st.write("**Testing Data:** 20%")
    st.write("**Number of Estimators:** 250")
    st.write("**Random State:** 42")

    st.markdown("---")

    st.subheader("About Evaluation Metrics")

    st.write("""
    - **R² Score:** Measures how well the model explains
      variation in house prices. Higher is better.
    - **MAE:** Average absolute difference between actual
      and predicted prices. Lower is better.
    - **RMSE:** Measures prediction error while giving
      greater weight to larger errors. Lower is better.
    """)

# ---------------- FOOTER ----------------

st.markdown("---")

st.markdown(
    "<center>🏡 House Price Prediction System | "
    "Developed using Machine Learning & Streamlit</center>",
    unsafe_allow_html=True
)
