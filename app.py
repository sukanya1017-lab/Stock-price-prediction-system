# ============================================================
# STOCK PRICE PREDICTION DASHBOARD - UPDATED VERSION
# Includes model-loading recovery and user feedback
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

# -------------------- PAGE CONFIGURATION --------------------
st.set_page_config(
    page_title="Stock Price Prediction",
    page_icon="ðŸ“ˆ",
    layout="wide",
    initial_sidebar_state="expanded",
)

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "stock_model.pkl"
FEEDBACK_PATH = BASE_DIR / "feedback.csv"

FEATURES = ["Date", "Open", "High", "Low", "Adj Close", "Volume"]
TARGET = "Close"

# -------------------- CUSTOM CSS --------------------
st.markdown(
    """
    <style>
    /* Colorful NOVA-style inspired dashboard theme */
    :root {
        --ink: #172554;
        --purple: #6d28d9;
        --blue: #2563eb;
        --cyan: #0891b2;
        --pink: #db2777;
    }

    .stApp {
        background:
            radial-gradient(circle at 8% 3%, rgba(99,102,241,.15), transparent 27%),
            radial-gradient(circle at 92% 10%, rgba(6,182,212,.13), transparent 25%),
            linear-gradient(135deg, #f8faff 0%, #eef2ff 48%, #fdf2f8 100%);
        color: #172554;
    }

    [data-testid="stHeader"] {
        background: rgba(255,255,255,.72);
    }

    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #172554 0%, #312e81 52%, #4c1d95 100%);
    }
    [data-testid="stSidebar"] * {
        color: #f8fafc !important;
    }
    [data-testid="stSidebar"] input,
    [data-testid="stSidebar"] textarea,
    [data-testid="stSidebar"] [data-baseweb="select"] {
        color: #172554 !important;
        background-color: #ffffff !important;
    }
    [data-testid="stSidebar"] button {
        background: linear-gradient(90deg, #06b6d4, #6366f1) !important;
        color: #ffffff !important;
        border: 0 !important;
        border-radius: 12px !important;
        font-weight: 700 !important;
    }

    .title {
        font-size: clamp(30px, 4vw, 46px);
        font-weight: 900;
        text-align: center;
        margin: 10px 0 4px;
        background: linear-gradient(90deg, #4f46e5, #0891b2, #db2777);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        letter-spacing: -1.2px;
    }
    .subtitle {
        text-align: center;
        font-size: 17px;
        color: #475569;
        margin-bottom: 24px;
        font-weight: 600;
    }

    div[data-testid="stMetric"] {
        background: linear-gradient(145deg, #ffffff, #eef2ff);
        border: 1px solid rgba(99,102,241,.18);
        padding: 18px 18px 14px;
        border-radius: 18px;
        box-shadow: 0 8px 24px rgba(49,46,129,.09);
        transition: transform .2s ease, box-shadow .2s ease;
    }
    div[data-testid="stMetric"]:hover {
        transform: translateY(-3px);
        box-shadow: 0 12px 28px rgba(49,46,129,.16);
    }
    div[data-testid="stMetricLabel"] {
        color: #4338ca !important;
        font-weight: 700 !important;
    }
    div[data-testid="stMetricValue"] {
        color: #172554 !important;
        font-weight: 850 !important;
    }

    h1, h2, h3 {
        color: #1e1b4b !important;
        font-weight: 800 !important;
    }
    [data-testid="stPlotlyChart"] {
        background: rgba(255,255,255,.88);
        padding: 10px;
        border: 1px solid rgba(99,102,241,.14);
        border-radius: 18px;
        box-shadow: 0 6px 20px rgba(30,41,59,.06);
    }

    .stButton > button, .stDownloadButton > button,
    div[data-testid="stFormSubmitButton"] > button {
        background: linear-gradient(90deg, #4f46e5, #7c3aed, #0891b2);
        color: #ffffff !important;
        border: 0;
        border-radius: 12px;
        padding: .65rem 1rem;
        font-weight: 750;
        box-shadow: 0 5px 14px rgba(79,70,229,.22);
    }
    .stButton > button:hover, .stDownloadButton > button:hover,
    div[data-testid="stFormSubmitButton"] > button:hover {
        border: 0;
        filter: brightness(1.08);
        box-shadow: 0 8px 20px rgba(79,70,229,.3);
    }

    div[data-testid="stForm"] {
        background: linear-gradient(135deg, #ffffff, #f5f3ff);
        border: 1px solid rgba(124,58,237,.2);
        padding: 20px;
        border-radius: 18px;
        box-shadow: 0 8px 24px rgba(49,46,129,.07);
    }
    div[data-testid="stAlert"] {
        border-radius: 14px;
    }
    hr {
        border-color: rgba(99,102,241,.2);
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# -------------------- LOAD HISTORICAL CSV --------------------
@st.cache_data
def load_stock_data():
    # The repository file uses one space. Keep alternatives for older copies.
    candidates = [
        BASE_DIR / "Stock Price Prediction.csv",
        BASE_DIR / "Stock  Price Prediction.csv",
        BASE_DIR / "stock_price_prediction.csv",
    ]
    csv_path = next((p for p in candidates if p.exists()), None)
    if csv_path is None:
        raise FileNotFoundError(
            "Could not find the historical CSV. Expected "
            "'Stock Price Prediction.csv' beside app.py."
        )

    data = pd.read_csv(csv_path)
    # Remove accidental whitespace around column headings.
    data.columns = [str(c).strip() for c in data.columns]

    required = ["Date", "Open", "High", "Low", "Adj Close", "Volume", "Close"]
    missing = [c for c in required if c not in data.columns]
    if missing:
        raise ValueError(
            "The CSV is missing these required columns: " + ", ".join(missing)
        )

    data["Date"] = pd.to_datetime(data["Date"], errors="coerce")
    for col in ["Open", "High", "Low", "Adj Close", "Volume", "Close"]:
        data[col] = pd.to_numeric(data[col], errors="coerce")

    data = data.dropna(subset=required).sort_values("Date").reset_index(drop=True)
    if data.empty:
        raise ValueError("The CSV has no usable rows after cleaning.")
    return data


try:
    df = load_stock_data()
except Exception as exc:
    st.error(f"Unable to load historical stock data: {exc}")
    st.stop()

# -------------------- MODEL LOAD / RECOVERY --------------------
def make_training_frame(data):
    frame = data.copy()
    frame["Date"] = frame["Date"].map(pd.Timestamp.toordinal)
    return frame[FEATURES], frame[TARGET]


@st.cache_resource
def get_model():
    """
    Prefer the saved model. If the pickle is incompatible with the current
    Python/scikit-learn environment, retrain a compatible Random Forest model.
    """
    if MODEL_PATH.exists():
        try:
            loaded_model = joblib.load(MODEL_PATH)
            return loaded_model, "Saved model loaded successfully."
        except Exception as exc:
            st.warning(
                "The saved stock_model.pkl could not be loaded in this "
                "deployment environment. A compatible Random Forest model "
                f"will be trained from the CSV instead. Technical detail: {exc}"
            )

    X_train, y_train = make_training_frame(df)
    if len(X_train) < 5:
        raise ValueError("At least 5 valid historical rows are needed to train.")

    replacement_model = RandomForestRegressor(
        n_estimators=200,
        random_state=42,
        n_jobs=-1,
    )
    replacement_model.fit(X_train, y_train)
    return replacement_model, "A replacement Random Forest model was trained from the CSV."


try:
    model, model_status = get_model()
except Exception as exc:
    st.error(f"Unable to load or train the prediction model: {exc}")
    st.stop()

# -------------------- TITLE --------------------
st.markdown(
    '<div class="title">ðŸ“ˆ Stock Price Prediction Dashboard</div>',
    unsafe_allow_html=True,
)
st.markdown(
    '<div class="subtitle">Machine Learning Based Stock Market Prediction</div>',
    unsafe_allow_html=True,
)
st.caption(f"Model status: {model_status}")
st.divider()

# -------------------- SIDEBAR INPUTS --------------------
st.sidebar.title("âš™ï¸ Prediction Settings")
st.sidebar.write("Enter stock information below to predict the closing price.")

selected_date = st.sidebar.date_input("ðŸ“… Select Date")
open_price = st.sidebar.number_input(
    "ðŸŸ¢ Open Price", min_value=0.0, value=180.0, step=0.10
)
high_price = st.sidebar.number_input(
    "ðŸ”º High Price", min_value=0.0, value=185.0, step=0.10
)
low_price = st.sidebar.number_input(
    "ðŸ”» Low Price", min_value=0.0, value=178.0, step=0.10
)
adj_close = st.sidebar.number_input(
    "ðŸ’° Adjusted Close", min_value=0.0, value=182.0, step=0.10
)
volume = st.sidebar.number_input(
    "ðŸ“Š Trading Volume", min_value=0, value=25000000, step=100000
)
predict_button = st.sidebar.button(
    "ðŸš€ Predict Stock Price", use_container_width=True
)
st.sidebar.divider()

# -------------------- DATASET METRICS --------------------
col1, col2, col3, col4 = st.columns(4)
col1.metric("ðŸ“Š Total Records", len(df))
col2.metric("ðŸ’° Latest Close", f"â‚¹ {df['Close'].iloc[-1]:.2f}")
col3.metric("ðŸ“ˆ Highest Price", f"â‚¹ {df['High'].max():.2f}")
col4.metric("ðŸ“‰ Lowest Price", f"â‚¹ {df['Low'].min():.2f}")

# -------------------- HISTORICAL PRICE --------------------
st.divider()
st.subheader("ðŸ“Š Historical Stock Price")
historical_fig = px.line(
    df, x="Date", y="Close", title="Historical Closing Price",
    labels={"Date": "Date", "Close": "Closing Price"},
)
historical_fig.update_layout(height=450, hovermode="x unified")
st.plotly_chart(historical_fig, use_container_width=True)

# -------------------- ACTUAL VS PREDICTED --------------------
model_data = df.copy()
model_data["Date"] = model_data["Date"].map(pd.Timestamp.toordinal)
X_all = model_data[FEATURES].copy()

try:
    df["Predicted Close"] = model.predict(X_all)
except Exception as exc:
    st.error(
        "The saved model's input format does not match this dashboard. "
        "Please retrain the model using the six features shown in the app. "
        f"Technical detail: {exc}"
    )
    st.stop()

st.divider()
st.subheader("ðŸ¤– Actual vs Predicted Stock Price")
prediction_fig = px.line(
    df, x="Date", y=["Close", "Predicted Close"],
    title="Actual vs Machine Learning Predicted Price",
    labels={"Date": "Date", "value": "Stock Price", "variable": "Price Type"},
)
prediction_fig.update_layout(height=500, hovermode="x unified", legend_title="Price")
st.plotly_chart(prediction_fig, use_container_width=True)

# -------------------- NEW PREDICTION --------------------
if predict_button:
    if high_price < low_price:
        st.error("High Price cannot be lower than Low Price.")
    else:
        input_data = pd.DataFrame([{
            "Date": pd.Timestamp(selected_date).toordinal(),
            "Open": open_price,
            "High": high_price,
            "Low": low_price,
            "Adj Close": adj_close,
            "Volume": volume,
        }], columns=FEATURES)

        try:
            prediction = float(model.predict(input_data)[0])
            difference = prediction - open_price
            percentage_change = (difference / open_price * 100) if open_price else 0.0

            st.divider()
            st.subheader("ðŸŽ¯ Prediction Result")
            r1, r2, r3 = st.columns(3)
            r1.metric("ðŸ’° Predicted Close Price", f"â‚¹ {prediction:.2f}")
            r2.metric(
                "ðŸ“Š Expected Change", f"â‚¹ {difference:.2f}",
                f"{percentage_change:.2f}%",
            )
            status = "ðŸ“ˆ Increase" if prediction > open_price else (
                "ðŸ“‰ Decrease" if prediction < open_price else "âž¡ï¸ Stable"
            )
            r3.metric("Prediction Status", status)

            future_row = pd.DataFrame({
                "Date": [pd.Timestamp(selected_date)],
                "Close": [np.nan],
                "Predicted Close": [prediction],
            })
            graph_data = pd.concat(
                [df[["Date", "Close", "Predicted Close"]], future_row],
                ignore_index=True,
            )
            st.subheader("ðŸ”® Historical + Future Prediction")
            future_fig = px.line(
                graph_data, x="Date", y=["Close", "Predicted Close"],
                title="Historical & Future Predicted Stock Price",
                labels={"Date": "Date", "value": "Stock Price", "variable": "Price Type"},
            )
            future_fig.update_layout(height=500, hovermode="x unified")
            st.plotly_chart(future_fig, use_container_width=True)

            if prediction > open_price:
                st.success(f"ðŸ“ˆ The model predicts a closing price of â‚¹{prediction:.2f}.")
            elif prediction < open_price:
                st.warning(f"ðŸ“‰ The model predicts a closing price of â‚¹{prediction:.2f}.")
            else:
                st.info(f"âž¡ï¸ The model predicts a closing price of â‚¹{prediction:.2f}.")
            st.caption(
                "Educational model output only; this is not a guaranteed market price "
                "or investment recommendation."
            )
        except Exception as exc:
            st.error(f"Prediction failed: {exc}")

# -------------------- MODEL INFORMATION --------------------
st.divider()
st.subheader("ðŸ“Š Model Information")
m1, m2, m3 = st.columns(3)
m1.metric("ðŸ¤– Algorithm", "Random Forest")
m2.metric("ðŸŒ³ Number of Trees", "200")
m3.metric("ðŸ“š Training Features", "6")

# -------------------- FEATURE IMPORTANCE --------------------
if hasattr(model, "feature_importances_"):
    st.divider()
    st.subheader("ðŸ” Feature Importance")
    importance_df = pd.DataFrame({
        "Feature": FEATURES,
        "Importance": model.feature_importances_,
    }).sort_values("Importance", ascending=False)
    importance_fig = px.bar(
        importance_df, x="Importance", y="Feature",
        orientation="h", title="Random Forest Feature Importance",
    )
    importance_fig.update_layout(height=400)
    st.plotly_chart(importance_fig, use_container_width=True)

# -------------------- DATASET PREVIEW / DOWNLOAD --------------------
st.divider()
st.subheader("ðŸ“‹ Dataset Preview")
st.dataframe(df.tail(10), use_container_width=True)
st.download_button(
    label="â¬‡ï¸ Download Prediction Results",
    data=df.to_csv(index=False).encode("utf-8"),
    file_name="stock_prediction_results.csv",
    mime="text/csv",
)

# ============================================================
# USER FEEDBACK
# ============================================================
st.divider()
st.subheader("ðŸ’¬ Share Your Feedback")
st.write("Please rate your experience and tell us how we can improve this dashboard.")

with st.form("user_feedback_form", clear_on_submit=True):
    rating = st.select_slider(
        "â­ Your rating",
        options=[1, 2, 3, 4, 5],
        value=5,
        format_func=lambda value: f"{value} star" + ("" if value == 1 else "s"),
    )
    feedback_category = st.selectbox(
        "Feedback type",
        ["Overall experience", "Prediction accuracy", "Dashboard design",
         "Ease of use", "Bug report", "Feature request", "Other"],
    )
    feedback_text = st.text_area(
        "Your comments or suggestions",
        placeholder="Write your feedback here...",
        max_chars=2000,
    )
    submitted = st.form_submit_button("ðŸ“¨ Submit Feedback", use_container_width=True)

if submitted:
    if not feedback_text.strip():
        st.warning("Please enter a comment before submitting feedback.")
    else:
        feedback_row = {
            "submitted_at_utc": datetime.utcnow().strftime("%Y-%m-%d %H:%M:%S UTC"),
            "rating": int(rating),
            "category": feedback_category,
            "comment": feedback_text.strip(),
        }
        try:
            file_exists = FEEDBACK_PATH.exists()
            with FEEDBACK_PATH.open("a", newline="", encoding="utf-8") as file:
                writer = csv.DictWriter(file, fieldnames=feedback_row.keys())
                if not file_exists:
                    writer.writeheader()
                writer.writerow(feedback_row)
            st.success("Thank you! Your feedback has been submitted.")
        except Exception as exc:
            st.error(f"Feedback could not be saved: {exc}")

# -------------------- ADMIN FEEDBACK VIEW --------------------
with st.expander("ðŸ” Admin: View Feedback"):
    try:
        admin_password = st.secrets.get("ADMIN_PASSWORD", "")
    except Exception:
        admin_password = ""
    if not admin_password:
        st.info(
            "Admin viewing is disabled until ADMIN_PASSWORD is added "
            "to Streamlit Cloud app Secrets."
        )
    else:
        entered_password = st.text_input(
            "Admin password", type="password", key="feedback_admin_password"
        )
        if entered_password and entered_password == admin_password:
            if FEEDBACK_PATH.exists():
                try:
                    feedback_df = pd.read_csv(FEEDBACK_PATH)
                    if not feedback_df.empty:
                        avg_rating = pd.to_numeric(
                            feedback_df["rating"], errors="coerce"
                        ).mean()
                        a1, a2 = st.columns(2)
                        a1.metric("Total feedback", len(feedback_df))
                        a2.metric(
                            "Average rating",
                            f"{avg_rating:.2f} / 5" if pd.notna(avg_rating) else "N/A",
                        )
                        st.dataframe(
                            feedback_df.sort_values(
                                "submitted_at_utc", ascending=False
                            ),
                            use_container_width=True,
                        )
                        st.download_button(
                            "â¬‡ï¸ Download feedback CSV",
                            data=feedback_df.to_csv(index=False).encode("utf-8"),
                            file_name="user_feedback.csv",
                            mime="text/csv",
                        )
                    else:
                        st.info("No feedback has been submitted yet.")
                except Exception as exc:
                    st.error(f"Could not read feedback: {exc}")
            else:
                st.info("No feedback has been submitted yet.")
        elif entered_password:
            st.error("Incorrect admin password.")

st.caption(
    "Note: This starter feedback store writes to feedback.csv on the app server. "
    "Streamlit Community Cloud local files are not guaranteed to persist across "
    "restarts/redeployments. For durable feedback storage, connect a hosted database "
    "such as Supabase or Google Sheets."
)
    


    
