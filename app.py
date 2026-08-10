# ============================================================
# STOCK PRICE PREDICTION - STREAMLIT APP
# ============================================================

import streamlit as st
import pandas as pd
import numpy as np
import joblib
import plotly.express as px

# ============================================================
# PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="Stock Price Prediction",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ============================================================
# CUSTOM CSS
# ============================================================

st.markdown("""
<style>

.main {
    background-color: #f5f7fa;
}

.title {
    font-size: 42px;
    font-weight: bold;
    text-align: center;
    margin-bottom: 5px;
}

.subtitle {
    text-align: center;
    font-size: 18px;
    margin-bottom: 25px;
}

div[data-testid="stMetric"] {
    background-color: white;
    padding: 15px;
    border-radius: 12px;
    box-shadow: 0px 3px 10px rgba(0,0,0,0.08);
}

</style>
""", unsafe_allow_html=True)

# ============================================================
# LOAD MACHINE LEARNING MODEL
# ============================================================

try:
    model = joblib.load("stock_model.pkl")
except FileNotFoundError:
    st.error(
        "❌ stock_model.pkl was not found. "
        "Please train your Random Forest model and save it first."
    )
    st.stop()

# ============================================================
# LOAD CSV DATA
# ============================================================

try:
    df = pd.read_csv("Stock  Price Prediction.csv")
except FileNotFoundError:
    st.error(
        "❌ Stock Price Prediction.csv was not found. "
        "Please keep the CSV file in the same folder as app.py."
    )
    st.stop()

# ============================================================
# DATA PREPROCESSING
# ============================================================

df.dropna(inplace=True)

# Convert Date
df["Date"] = pd.to_datetime(df["Date"])

# ============================================================
# TITLE
# ============================================================

st.markdown(
    '<div class="title">📈 Stock Price Prediction Dashboard</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">'
    'Machine Learning Based Stock Market Prediction'
    '</div>',
    unsafe_allow_html=True
)

st.divider()

# ============================================================
# SIDEBAR
# ============================================================

st.sidebar.title("⚙️ Prediction Settings")

st.sidebar.write(
    "Enter stock information below to predict the closing price."
)

date = st.sidebar.date_input(
    "📅 Select Date"
)

open_price = st.sidebar.number_input(
    "🟢 Open Price",
    min_value=0.0,
    value=180.0,
    step=0.10
)

high_price = st.sidebar.number_input(
    "🔺 High Price",
    min_value=0.0,
    value=185.0,
    step=0.10
)

low_price = st.sidebar.number_input(
    "🔻 Low Price",
    min_value=0.0,
    value=178.0,
    step=0.10
)

adj_close = st.sidebar.number_input(
    "💰 Adjusted Close",
    min_value=0.0,
    value=182.0,
    step=0.10
)

volume = st.sidebar.number_input(
    "📊 Trading Volume",
    min_value=0,
    value=25000000,
    step=100000
)

predict_button = st.sidebar.button(
    "🚀 Predict Stock Price",
    use_container_width=True
)

st.sidebar.divider()



# ============================================================
# DATASET INFORMATION
# ============================================================

col1, col2, col3, col4 = st.columns(4)

with col1:
    st.metric(
        "📊 Total Records",
        len(df)
    )

with col2:
    st.metric(
        "💰 Latest Close",
        f"₹ {df['Close'].iloc[-1]:.2f}"
    )

with col3:
    st.metric(
        "📈 Highest Price",
        f"₹ {df['High'].max():.2f}"
    )

with col4:
    st.metric(
        "📉 Lowest Price",
        f"₹ {df['Low'].min():.2f}"
    )

# ============================================================
# HISTORICAL STOCK PRICE
# ============================================================

st.divider()

st.subheader("📊 Historical Stock Price")

historical_fig = px.line(
    df,
    x="Date",
    y="Close",
    title="Historical Closing Price",
    labels={
        "Date": "Date",
        "Close": "Closing Price"
    }
)

historical_fig.update_layout(
    height=450,
    hovermode="x unified"
)

st.plotly_chart(
    historical_fig,
    use_container_width=True
)

# ============================================================
# CREATE PREDICTIONS FOR EXISTING DATA
# ============================================================

model_data = df.copy()

model_data["Date_Number"] = model_data["Date"].map(
    pd.Timestamp.toordinal
)

X_all = model_data[
    [
        "Date_Number",
        "Open",
        "High",
        "Low",
        "Adj Close",
        "Volume"
    ]
].copy()

# Rename Date_Number to Date because the trained model
# expects the feature name "Date"

X_all.rename(
    columns={"Date_Number": "Date"},
    inplace=True
)

# Make predictions
df["Predicted Close"] = model.predict(X_all)

# ============================================================
# ACTUAL VS PREDICTED GRAPH
# ============================================================

st.divider()

st.subheader("🤖 Actual vs Predicted Stock Price")

prediction_fig = px.line(
    df,
    x="Date",
    y=["Close", "Predicted Close"],
    title="Actual vs Machine Learning Predicted Price",
    labels={
        "Date": "Date",
        "value": "Stock Price",
        "variable": "Price Type"
    }
)

prediction_fig.update_layout(
    height=500,
    hovermode="x unified",
    legend_title="Price"
)

st.plotly_chart(
    prediction_fig,
    use_container_width=True
)

# ============================================================
# NEW STOCK PRICE PREDICTION
# ============================================================

if predict_button:

    # Create input DataFrame
    input_data = pd.DataFrame({
        "Date": [
            pd.Timestamp(date).toordinal()
        ],
        "Open": [
            open_price
        ],
        "High": [
            high_price
        ],
        "Low": [
            low_price
        ],
        "Adj Close": [
            adj_close
        ],
        "Volume": [
            volume
        ]
    })

    # Predict
    prediction = model.predict(input_data)[0]

    # Difference from Open
    difference = prediction - open_price

    # Percentage change
    percentage_change = (
        (difference / open_price) * 100
        if open_price != 0
        else 0
    )

    # ========================================================
    # PREDICTION RESULT
    # ========================================================

    st.divider()

    st.subheader("🎯 Prediction Result")

    result_col1, result_col2, result_col3 = st.columns(3)

    with result_col1:
        st.metric(
            "💰 Predicted Close Price",
            f"₹ {prediction:.2f}"
        )

    with result_col2:
        st.metric(
            "📊 Expected Change",
            f"₹ {difference:.2f}",
            f"{percentage_change:.2f}%"
        )

    with result_col3:

        if prediction > open_price:
            status = "📈 Increase"
        elif prediction < open_price:
            status = "📉 Decrease"
        else:
            status = "➡️ Stable"

        st.metric(
            "Prediction Status",
            status
        )

    # ========================================================
    # ADD FUTURE PREDICTION TO GRAPH
    # ========================================================

    future_row = pd.DataFrame({
        "Date": [
            pd.Timestamp(date)
        ],
        "Close": [
            np.nan
        ],
        "Predicted Close": [
            prediction
        ]
    })

    graph_data = pd.concat(
        [
            df[
                [
                    "Date",
                    "Close",
                    "Predicted Close"
                ]
            ],
            future_row
        ],
        ignore_index=True
    )

    st.subheader("🔮 Historical + Future Prediction")

    future_fig = px.line(
        graph_data,
        x="Date",
        y=["Close", "Predicted Close"],
        title="Historical & Future Predicted Stock Price",
        labels={
            "Date": "Date",
            "value": "Stock Price",
            "variable": "Price Type"
        }
    )

    future_fig.update_layout(
        height=500,
        hovermode="x unified"
    )

    st.plotly_chart(
        future_fig,
        use_container_width=True
    )

    # ========================================================
    # PREDICTION MESSAGE
    # ========================================================

    if prediction > open_price:

        st.success(
            f"📈 The model predicts a closing price of "
            f"₹{prediction:.2f}."
        )

    elif prediction < open_price:

        st.warning(
            f"📉 The model predicts a closing price of "
            f"₹{prediction:.2f}."
        )

    else:

        st.info(
            f"➡️ The model predicts a closing price of "
            f"₹{prediction:.2f}."
        )

# ============================================================
# MODEL PERFORMANCE
# ============================================================

st.divider()

st.subheader("📊 Model Information")

m1, m2, m3 = st.columns(3)

with m1:
    st.metric(
        "🤖 Algorithm",
        "Random Forest"
    )

with m2:
    st.metric(
        "🌳 Number of Trees",
        "200"
    )

with m3:
    st.metric(
        "📚 Training Features",
        "6"
    )

# ============================================================
# FEATURE IMPORTANCE
# ============================================================

st.divider()

st.subheader("🔍 Feature Importance")

features = [
    "Date",
    "Open",
    "High",
    "Low",
    "Adj Close",
    "Volume"
]

importance_df = pd.DataFrame({
    "Feature": features,
    "Importance": model.feature_importances_
})

importance_df = importance_df.sort_values(
    "Importance",
    ascending=False
)

importance_fig = px.bar(
    importance_df,
    x="Importance",
    y="Feature",
    orientation="h",
    title="Random Forest Feature Importance"
)

importance_fig.update_layout(
    height=400
)

st.plotly_chart(
    importance_fig,
    use_container_width=True
)

# ============================================================
# DATASET PREVIEW
# ============================================================

st.divider()

st.subheader("📋 Dataset Preview")

st.dataframe(
    df.tail(10),
    use_container_width=True
)

# ============================================================
# DOWNLOAD DATA
# ============================================================

csv_data = df.to_csv(index=False)

st.download_button(
    label="⬇️ Download Prediction Results",
    data=csv_data,
    file_name="stock_prediction_results.csv",
    mime="text/csv"
)


