# ============================================================
# SMARTSTOCK PREDICTOR
# Stock Price Prediction + Feedback + Admin Dashboard
# ============================================================

from pathlib import Path
from datetime import datetime
import csv

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

from sklearn.ensemble import RandomForestRegressor

# ============================================================
# PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="SmartStock Predictor",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded"
)

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "stock_model.pkl"
FEEDBACK_PATH = BASE_DIR / "feedback.csv"

FEATURES = [
    "Date", "Open", "High", "Low", "Adj Close", "Volume"
]

TARGET = "Close"

FEEDBACK_COLUMNS = [
    "Date_Time", "Name", "Email",
    "Rating", "Category", "Feedback"
]

# ============================================================
# CUSTOM CSS
# ============================================================

st.markdown("""
<style>

.stApp {
    background:
    radial-gradient(circle at 8% 3%, rgba(99,102,241,.15), transparent 27%),
    radial-gradient(circle at 92% 10%, rgba(6,182,212,.13), transparent 25%),
    linear-gradient(135deg, #f8faff, #eef2ff, #fdf2f8);
}

[data-testid="stSidebar"] {
    background: linear-gradient(
        180deg, #172554, #312e81, #4c1d95
    );
}

[data-testid="stSidebar"] * {
    color: white !important;
}

.title {
    font-size: 42px;
    font-weight: 900;
    text-align: center;
    background: linear-gradient(
        90deg, #4f46e5, #0891b2, #db2777
    );
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
}

.subtitle {
    text-align: center;
    font-size: 17px;
    color: #475569;
    font-weight: 600;
}

div[data-testid="stMetric"] {
    background: linear-gradient(145deg, white, #eef2ff);
    border: 1px solid rgba(99,102,241,.18);
    padding: 18px;
    border-radius: 18px;
    box-shadow: 0 8px 24px rgba(49,46,129,.09);
}

.stButton > button,
.stDownloadButton > button,
div[data-testid="stFormSubmitButton"] > button {
    background: linear-gradient(
        90deg, #4f46e5, #7c3aed, #0891b2
    );
    color: white !important;
    border: 0;
    border-radius: 12px;
    font-weight: 750;
}

div[data-testid="stForm"] {
    background: linear-gradient(135deg, white, #f5f3ff);
    border: 1px solid rgba(124,58,237,.2);
    padding: 20px;
    border-radius: 18px;
}

h1, h2, h3 {
    color: #1e1b4b !important;
}

</style>
""", unsafe_allow_html=True)

# ============================================================
# FEEDBACK CSV LOADER
# ============================================================

def load_feedback_data():

    if not FEEDBACK_PATH.exists():
        return pd.DataFrame(columns=FEEDBACK_COLUMNS)

    records = []

    with FEEDBACK_PATH.open(
        "r", newline="", encoding="utf-8-sig"
    ) as file:

        reader = csv.reader(file)
        header = next(reader, [])

        for row in reader:

            if not row:
                continue

            if len(row) > len(header) and header:
                row = row[:len(header)-1] + [
                    ",".join(row[len(header)-1:])
                ]

            row = row[:len(header)] + [
                ""
            ] * max(0, len(header) - len(row))

            record = dict(zip(header, row))

            records.append({
                "Date_Time": record.get(
                    "Date_Time",
                    record.get("submitted_at_utc", "")
                ),
                "Name": record.get("Name", ""),
                "Email": record.get("Email", ""),
                "Rating": record.get(
                    "Rating", record.get("rating", "")
                ),
                "Category": record.get(
                    "Category", record.get("category", "")
                ),
                "Feedback": record.get(
                    "Feedback", record.get("comment", "")
                )
            })

    return pd.DataFrame(
        records,
        columns=FEEDBACK_COLUMNS
    )

# ============================================================
# LOAD HISTORICAL DATASET
# ============================================================

@st.cache_data
def load_stock_data():

    candidates = [
        BASE_DIR / "Stock Price Prediction.csv",
        BASE_DIR / "Stock  Price Prediction.csv",
        BASE_DIR / "stock_price_prediction.csv"
    ]

    csv_path = next(
        (p for p in candidates if p.exists()),
        None
    )

    if csv_path is None:
        raise FileNotFoundError(
            "Stock Price Prediction.csv not found."
        )

    data = pd.read_csv(csv_path)

    data.columns = [
        str(c).strip() for c in data.columns
    ]

    required = [
        "Date", "Open", "High", "Low",
        "Adj Close", "Volume", "Close"
    ]

    missing = [
        c for c in required if c not in data.columns
    ]

    if missing:
        raise ValueError(
            "Missing columns: " + ", ".join(missing)
        )

    data["Date"] = pd.to_datetime(
        data["Date"], errors="coerce"
    )

    for col in [
        "Open", "High", "Low",
        "Adj Close", "Volume", "Close"
    ]:
        data[col] = pd.to_numeric(
            data[col], errors="coerce"
        )

    data = data.dropna(
        subset=required
    ).sort_values("Date").reset_index(drop=True)

    if data.empty:
        raise ValueError(
            "Dataset contains no usable rows."
        )

    return data


try:
    df = load_stock_data()

except Exception as e:
    st.error(f"Dataset error: {e}")
    st.stop()

# ============================================================
# MODEL TRAINING / LOADING
# ============================================================

def make_training_frame(data):

    frame = data.copy()

    frame["Date"] = frame["Date"].map(
        pd.Timestamp.toordinal
    )

    return frame[FEATURES], frame[TARGET]


@st.cache_resource
def get_model():

    if MODEL_PATH.exists():

        try:
            saved_model = joblib.load(MODEL_PATH)

            return (
                saved_model,
                "Saved model loaded successfully."
            )

        except Exception:
            st.warning(
                "Saved model could not be loaded. "
                "Training a replacement model."
            )

    X_train, y_train = make_training_frame(df)

    if len(X_train) < 5:
        raise ValueError(
            "At least 5 historical records are required."
        )

    new_model = RandomForestRegressor(
        n_estimators=200,
        random_state=42,
        n_jobs=-1
    )

    new_model.fit(X_train, y_train)

    return (
        new_model,
        "New Random Forest model trained successfully."
    )


try:
    model, model_status = get_model()

except Exception as e:
    st.error(f"Model error: {e}")
    st.stop()

# ============================================================
# TITLE
# ============================================================

st.markdown(
    '<div class="title">📈 SmartStock Predictor</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">'
    'Machine Learning Based Stock Market Prediction'
    '</div>',
    unsafe_allow_html=True
)

st.caption(f"Model Status: {model_status}")

st.divider()

# ============================================================
# SIDEBAR PREDICTION INPUTS
# ============================================================

st.sidebar.title("⚙️ Prediction Settings")

st.sidebar.write(
    "Enter stock information to predict the closing price."
)

selected_date = st.sidebar.date_input(
    "Select Prediction Date"
)

open_price = st.sidebar.number_input(
    "Open Price",
    min_value=0.0,
    value=180.0,
    step=0.10
)

high_price = st.sidebar.number_input(
    "High Price",
    min_value=0.0,
    value=185.0,
    step=0.10
)

low_price = st.sidebar.number_input(
    "Low Price",
    min_value=0.0,
    value=178.0,
    step=0.10
)

adj_close = st.sidebar.number_input(
    "Adjusted Close",
    min_value=0.0,
    value=182.0,
    step=0.10
)

volume = st.sidebar.number_input(
    "Trading Volume",
    min_value=0,
    value=25000000,
    step=100000
)

predict_button = st.sidebar.button(
    "🔮 Predict Stock Price",
    use_container_width=True
)

st.sidebar.divider()

# ============================================================
# DATASET METRICS
# ============================================================

col1, col2, col3, col4 = st.columns(4)

col1.metric("Total Records", len(df))

col2.metric(
    "Latest Close",
    f"Rs {df['Close'].iloc[-1]:.2f}"
)

col3.metric(
    "Highest Price",
    f"Rs {df['High'].max():.2f}"
)

col4.metric(
    "Lowest Price",
    f"Rs {df['Low'].min():.2f}"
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
# ACTUAL VS PREDICTED
# ============================================================

model_data = df.copy()

model_data["Date"] = model_data["Date"].map(
    pd.Timestamp.toordinal
)

X_all = model_data[FEATURES].copy()

try:
    df["Predicted Close"] = model.predict(X_all)

except Exception as e:
    st.error(f"Prediction format error: {e}")
    st.stop()

st.divider()

st.subheader("📈 Actual vs Predicted Stock Price")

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
    hovermode="x unified"
)

st.plotly_chart(
    prediction_fig,
    use_container_width=True
)

# ============================================================
# NEW STOCK PREDICTION
# ============================================================

if predict_button:

    if high_price < low_price:
        st.error(
            "High Price cannot be lower than Low Price."
        )

    elif high_price < open_price or low_price > open_price:
        st.error(
            "Open Price should be between Low Price and High Price."
        )

    else:

        input_data = pd.DataFrame([{
            "Date": pd.Timestamp(
                selected_date
            ).toordinal(),

            "Open": open_price,
            "High": high_price,
            "Low": low_price,
            "Adj Close": adj_close,
            "Volume": volume

        }], columns=FEATURES)

        try:

            prediction = float(
                model.predict(input_data)[0]
            )

            difference = prediction - open_price

            percentage_change = (
                difference / open_price * 100
                if open_price else 0.0
            )

            st.divider()

            st.subheader("🔮 Prediction Result")

            r1, r2, r3 = st.columns(3)

            r1.metric(
                "Predicted Close Price",
                f"Rs {prediction:.2f}"
            )

            r2.metric(
                "Expected Change",
                f"Rs {difference:.2f}",
                f"{percentage_change:.2f}%"
            )

            status = (
                "Increase" if prediction > open_price
                else "Decrease" if prediction < open_price
                else "Stable"
            )

            r3.metric(
                "Prediction Status",
                status
            )

            future_row = pd.DataFrame({
                "Date": [pd.Timestamp(selected_date)],
                "Close": [np.nan],
                "Predicted Close": [prediction]
            })

            graph_data = pd.concat(
                [
                    df[[
                        "Date", "Close", "Predicted Close"
                    ]],
                    future_row
                ],
                ignore_index=True
            )

            st.subheader(
                "Historical + Future Prediction"
            )

            future_fig = px.line(
                graph_data,
                x="Date",
                y=["Close", "Predicted Close"],
                title="Historical & Future Predicted Stock Price"
            )

            future_fig.update_layout(
                height=500,
                hovermode="x unified"
            )

            st.plotly_chart(
                future_fig,
                use_container_width=True
            )

            st.caption(
                "Educational model output only. "
                "This is not a guaranteed market price "
                "or investment recommendation."
            )

        except Exception as e:
            st.error(f"Prediction failed: {e}")

# ============================================================
# MODEL INFORMATION
# ============================================================

st.divider()

st.subheader("🤖 Model Information")

m1, m2, m3 = st.columns(3)

m1.metric("Algorithm", "Random Forest")
m2.metric("Number of Trees", "200")
m3.metric("Training Features", "6")

# ============================================================
# FEATURE IMPORTANCE
# ============================================================

if hasattr(model, "feature_importances_"):

    st.divider()

    st.subheader("📊 Feature Importance")

    importance_df = pd.DataFrame({
        "Feature": FEATURES,
        "Importance": model.feature_importances_
    }).sort_values(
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

    st.plotly_chart(
        importance_fig,
        use_container_width=True
    )

# ============================================================
# DATASET PREVIEW AND DOWNLOAD
# ============================================================

st.divider()

st.subheader("📁 Dataset Preview")

st.dataframe(
    df.tail(10),
    use_container_width=True
)

st.download_button(
    "Download Prediction Results",
    data=df.to_csv(
        index=False
    ).encode("utf-8"),
    file_name="stock_prediction_results.csv",
    mime="text/csv"
)

# ============================================================
# USER FEEDBACK SYSTEM
# ============================================================

st.divider()

st.subheader("💬 Share Your Feedback")

st.write(
    "Please rate your experience and share your suggestions."
)

with st.form(
    "user_feedback_form",
    clear_on_submit=True
):

    name = st.text_input("Your Name")

    email = st.text_input(
        "Email Address (Optional)"
    )

    rating = st.select_slider(
        "Your Rating",
        options=[1, 2, 3, 4, 5],
        value=5,
        format_func=lambda x: (
            f"{x} Star" if x == 1 else f"{x} Stars"
        )
    )

    category = st.selectbox(
        "Feedback Type",
        [
            "Overall Experience",
            "Prediction Accuracy",
            "Dashboard Design",
            "Ease of Use",
            "Bug Report",
            "Feature Request",
            "Other"
        ]
    )

    comment = st.text_area(
        "Your Comments or Suggestions",
        placeholder="Write your feedback here...",
        max_chars=2000
    )

    submitted = st.form_submit_button(
        "Submit Feedback",
        use_container_width=True
    )

if submitted:

    if not name.strip():
        st.warning("Please enter your name.")

    elif not comment.strip():
        st.warning("Please enter your feedback.")

    else:

        feedback_row = {
            "Date_Time": datetime.now().strftime(
                "%Y-%m-%d %H:%M:%S"
            ),
            "Name": name.strip(),
            "Email": email.strip(),
            "Rating": int(rating),
            "Category": category,
            "Feedback": comment.strip()
        }

        try:

            old_feedback = load_feedback_data()

            new_feedback = pd.DataFrame(
                [feedback_row],
                columns=FEEDBACK_COLUMNS
            )

            all_feedback = pd.concat(
                [old_feedback, new_feedback],
                ignore_index=True
            )

            all_feedback.to_csv(
                FEEDBACK_PATH,
                index=False,
                encoding="utf-8"
            )

            st.success(
                "Thank you! Your feedback has been submitted."
            )

        except Exception as e:
            st.error(
                f"Feedback could not be saved: {e}"
            )

# ============================================================
# ADMIN DASHBOARD
# ============================================================

st.divider()

st.subheader("🔐 Admin Dashboard")

try:
    admin_password = st.secrets.get(
        "ADMIN_PASSWORD", ""
    )
except Exception:
    admin_password = ""

if not admin_password:

    st.info(
        "Admin viewing is disabled. "
        "Please configure ADMIN_PASSWORD in Streamlit Cloud Secrets."
    )

else:

    entered_password = st.text_input(
        "Enter Admin Password",
        type="password",
        key="feedback_admin_password"
    )

    if entered_password:

        if entered_password == admin_password:

            st.success("Admin login successful!")

            try:

                feedback_df = load_feedback_data()

                if not feedback_df.empty:

                    avg_rating = pd.to_numeric(
                        feedback_df["Rating"],
                        errors="coerce"
                    ).mean()

                    a1, a2 = st.columns(2)

                    a1.metric(
                        "Total Feedback",
                        len(feedback_df)
                    )

                    a2.metric(
                        "Average Rating",
                        (
                            f"{avg_rating:.2f} / 5"
                            if pd.notna(avg_rating)
                            else "N/A"
                        )
                    )

                    st.subheader("All User Feedback")

                    st.dataframe(
                        feedback_df,
                        use_container_width=True
                    )

                    st.download_button(
                        "📥 Download Feedback CSV",
                        data=feedback_df.to_csv(
                            index=False
                        ).encode("utf-8"),
                        file_name="SmartStock_Feedback.csv",
                        mime="text/csv"
                    )

                else:

                    st.info(
                        "No feedback submitted yet."
                    )

            except Exception as e:

                st.error(
                    f"Could not read feedback: {e}"
                )

        else:

            st.error("Incorrect admin password.")

# ============================================================
# FOOTER
# ============================================================

st.divider()

st.caption(
    "SmartStock Predictor | Machine Learning Project | "
    "Educational predictions only."
)

st.caption(
    "Feedback is stored in a local CSV file. "
    "Streamlit Cloud does not guarantee that local files "
    "will persist across restarts or redeployments."
)
