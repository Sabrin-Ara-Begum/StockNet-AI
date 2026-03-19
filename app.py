import time
import numpy as np
import pandas as pd
import yfinance as yf
import streamlit as st
import matplotlib.pyplot as plt
import plotly.graph_objects as go
from datetime import date

from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


st.set_page_config(
    page_title="AI Stock Insight Dashboard",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.title("AI Stock Insight Dashboard")
st.markdown("---")
st.caption("Stock trend analysis, live updates, and next-day price forecasting")


# ---------------- SESSION STATE DEFAULTS ----------------
today = date.today()

if "start_date" not in st.session_state:
    st.session_state.start_date = date(2015, 1, 1)

if "end_date" not in st.session_state:
    st.session_state.end_date = today


# ---------------- HELPERS ----------------
def get_display_ticker(market, raw_stock):
    raw_stock = raw_stock.upper().strip()
    if market == "India (NSE)":
        return raw_stock if raw_stock.endswith(".NS") else f"{raw_stock}.NS"
    return raw_stock


def flatten_columns(df):
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = [col[0] if isinstance(col, tuple) else col for col in df.columns]
    return df


def download_live_data(ticker):
    live_df = pd.DataFrame()
    live_mode = "intraday"

    try:
        live_df = yf.download(
            tickers=ticker,
            period="1d",
            interval="1m",
            auto_adjust=True,
            progress=False,
        )
    except Exception:
        live_df = pd.DataFrame()

    if live_df.empty:
        live_mode = "daily fallback"
        try:
            live_df = yf.download(
                tickers=ticker,
                period="5d",
                interval="1d",
                auto_adjust=True,
                progress=False,
            )
        except Exception:
            live_df = pd.DataFrame()

    return live_df, live_mode


# ---------------- SIDEBAR ----------------
st.sidebar.header("Input Settings")

market = st.sidebar.selectbox(
    "Select Market",
    ["US / Global", "India (NSE)"]
)

raw_stock = st.sidebar.text_input("Enter Stock Symbol", "TSLA")
stock = get_display_ticker(market, raw_stock)

start = st.sidebar.date_input(
    "Start Date",
    key="start_date"
)

end = st.sidebar.date_input(
    "End Date",
    key="end_date"
)

st.sidebar.subheader("Live Update Settings")
auto_refresh = st.sidebar.checkbox("Enable auto refresh", value=False)
refresh_seconds = st.sidebar.selectbox(
    "Refresh every (seconds)",
    [15, 30, 60, 120],
    index=2
)

refresh_now = st.sidebar.button("Refresh now")

st.sidebar.markdown("### Examples")
if market == "India (NSE)":
    st.sidebar.write("TATAMOTORS, RELIANCE, INFY, TCS")
else:
    st.sidebar.write("TSLA, AAPL, MSFT, GOOG")

st.sidebar.write(f"Using ticker: **{stock}**")

if start >= end:
    st.error("End date must be after start date.")
    st.stop()

if refresh_now:
    st.rerun()


# ---------------- LIVE SECTION ----------------
st.subheader(f"Live Market Snapshot: {stock}")

live_data, live_mode = download_live_data(stock)

if live_data.empty:
    st.warning("Could not fetch live or recent market snapshot data for this stock.")
else:
    live_data = live_data.reset_index()
    live_data = flatten_columns(live_data)

    if "Close" not in live_data.columns:
        st.warning("Live data was fetched, but the Close column is missing.")
    else:
        latest_live_price = float(live_data["Close"].iloc[-1])
        first_live_price = float(live_data["Close"].iloc[0])
        intraday_change = latest_live_price - first_live_price
        intraday_change_pct = (intraday_change / first_live_price) * 100 if first_live_price != 0 else 0

        c1, c2, c3 = st.columns(3)
        c1.metric("Latest Price", f"{latest_live_price:.2f}")
        c2.metric("Change", f"{intraday_change:.2f}")
        c3.metric("Change %", f"{intraday_change_pct:.2f}%")

        if live_mode == "daily fallback":
            st.info("1-minute intraday data is not available for this stock right now, so recent daily data is shown instead.")
        else:
            st.caption("Note: Yahoo-based live data may still be delayed for some markets.")

        fig_live = plt.figure(figsize=(12, 4))
        x_col = "Datetime" if "Datetime" in live_data.columns else live_data.columns[0]
        plt.plot(live_data[x_col], live_data["Close"], label="Live / Recent Close")
        plt.xlabel("Time")
        plt.ylabel("Price")
        plt.legend()
        plt.xticks(rotation=45)
        st.pyplot(fig_live)


# ---------------- HISTORICAL DATA ----------------
try:
    data = yf.download(
        stock,
        start=start,
        end=end,
        auto_adjust=True,
        progress=False
    )
except Exception as e:
    st.error(f"Error downloading historical data: {e}")
    st.stop()

if data.empty:
    st.error("No historical data found. Try another stock symbol or market.")
    st.stop()

data = data.reset_index()
data = flatten_columns(data)

required_cols = ["Date", "Open", "High", "Low", "Close", "Volume"]
for col in required_cols:
    if col not in data.columns:
        st.error(f"Required column '{col}' not found in downloaded data.")
        st.stop()

data = data[["Date", "Open", "High", "Low", "Close", "Volume"]].dropna().copy()

if len(data) < 30:
    st.error("Not enough data to analyze this stock.")
    st.stop()


# ---------------- FEATURES ----------------
data["Daily Return %"] = data["Close"].pct_change() * 100
data["MA20"] = data["Close"].rolling(20).mean()
data["MA50"] = data["Close"].rolling(50).mean()
data["MA100"] = data["Close"].rolling(100).mean()
data["MA200"] = data["Close"].rolling(200).mean()

latest_close = float(data["Close"].iloc[-1])
first_close = float(data["Close"].iloc[0])
overall_change_pct = ((latest_close - first_close) / first_close) * 100
avg_daily_return = float(data["Daily Return %"].dropna().mean())
volatility = float(data["Daily Return %"].dropna().std())


# ---------------- OVERVIEW ----------------
st.subheader(f"Overview for {stock}")
m1, m2, m3, m4 = st.columns(4)
m1.metric("Latest Close", f"{latest_close:.2f}")
m2.metric("Overall Return", f"{overall_change_pct:.2f}%")
m3.metric("Avg Daily Return", f"{avg_daily_return:.2f}%")
m4.metric("Volatility", f"{volatility:.2f}%")

st.subheader("Recent Stock Data")
st.dataframe(data.tail(15), use_container_width=True)


# ---------------- CANDLESTICK CHART ----------------
st.subheader("Candlestick Chart")

candlestick_fig = go.Figure(
    data=[
        go.Candlestick(
            x=data["Date"],
            open=data["Open"],
            high=data["High"],
            low=data["Low"],
            close=data["Close"],
            name="OHLC"
        )
    ]
)

candlestick_fig.update_layout(
    xaxis_title="Date",
    yaxis_title="Price",
    xaxis_rangeslider_visible=False,
    height=600
)

st.plotly_chart(candlestick_fig, use_container_width=True)


# ---------------- CHARTS ----------------
st.subheader("Closing Price Trend")
fig1 = plt.figure(figsize=(12, 5))
plt.plot(data["Date"], data["Close"], label="Close Price")
plt.xlabel("Date")
plt.ylabel("Price")
plt.legend()
plt.xticks(rotation=45)
st.pyplot(fig1)

st.subheader("Moving Average Analysis")
fig2 = plt.figure(figsize=(12, 5))
plt.plot(data["Date"], data["Close"], label="Close Price")
plt.plot(data["Date"], data["MA20"], label="MA20")
plt.plot(data["Date"], data["MA50"], label="MA50")
plt.plot(data["Date"], data["MA100"], label="MA100")
plt.xlabel("Date")
plt.ylabel("Price")
plt.legend()
plt.xticks(rotation=45)
st.pyplot(fig2)

st.subheader("Long-Term Trend: MA100 vs MA200")
fig3 = plt.figure(figsize=(12, 5))
plt.plot(data["Date"], data["Close"], label="Close Price")
plt.plot(data["Date"], data["MA100"], label="MA100")
plt.plot(data["Date"], data["MA200"], label="MA200")
plt.xlabel("Date")
plt.ylabel("Price")
plt.legend()
plt.xticks(rotation=45)
st.pyplot(fig3)


# ---------------- ML MODEL ----------------
ml_data = data[["Close"]].copy()

for i in range(1, 6):
    ml_data[f"Close_lag_{i}"] = ml_data["Close"].shift(i)

ml_data["Target"] = ml_data["Close"].shift(-1)
ml_data = ml_data.dropna().copy()

feature_cols = [f"Close_lag_{i}" for i in range(1, 6)]
X = ml_data[feature_cols]
y = ml_data["Target"]

if len(ml_data) < 10:
    st.error("Not enough processed data to train the model.")
    st.stop()

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, shuffle=False
)

model = LinearRegression()
model.fit(X_train, y_train)
predictions = model.predict(X_test)

mae = mean_absolute_error(y_test, predictions)
mse = mean_squared_error(y_test, predictions)
rmse = np.sqrt(mse)
r2 = r2_score(y_test, predictions)


# ---------------- MODEL PERFORMANCE ----------------
st.subheader("Prediction Model Performance")
p1, p2, p3, p4 = st.columns(4)
p1.metric("MAE", f"{mae:.2f}")
p2.metric("MSE", f"{mse:.2f}")
p3.metric("RMSE", f"{rmse:.2f}")
p4.metric("R² Score", f"{r2:.4f}")

st.subheader("Actual vs Predicted Closing Price")
fig5 = plt.figure(figsize=(12, 5))
plt.plot(y_test.values, label="Actual Price")
plt.plot(predictions, label="Predicted Price")
plt.xlabel("Time Step")
plt.ylabel("Price")
plt.legend()
st.pyplot(fig5)


# ---------------- FORECAST SUMMARY ----------------
latest_values = data["Close"].tail(5).values[::-1]
latest_df = pd.DataFrame([latest_values], columns=feature_cols)
next_day_prediction = float(model.predict(latest_df)[0])

st.subheader("Forecast Summary")
f1, f2 = st.columns(2)
f1.metric("Last Closing Price", f"{latest_close:.2f}")
f2.metric("Predicted Next Close", f"{next_day_prediction:.2f}")


# ---------------- SIGNALS ----------------
st.subheader("Trading Signal")

if next_day_prediction > latest_close * 1.01:
    st.success("BUY SIGNAL")
elif next_day_prediction < latest_close * 0.99:
    st.error("SELL SIGNAL")
else:
    st.info("HOLD / WAIT")

if next_day_prediction > latest_close:
    st.success("Bullish Signal: Model suggests a possible upward move.")
elif next_day_prediction < latest_close:
    st.warning("Bearish Signal: Model suggests a possible downward move.")
else:
    st.info("Neutral Signal: Model suggests little change.")


# ---------------- AI INSIGHT SUMMARY ----------------
st.subheader("AI Insight Summary")

if latest_close > data["MA50"].iloc[-1] and latest_close > data["MA100"].iloc[-1]:
    trend = "strong uptrend"
elif latest_close < data["MA50"].iloc[-1] and latest_close < data["MA100"].iloc[-1]:
    trend = "downtrend"
else:
    trend = "sideways movement"

volatility_level = "high" if volatility > 2 else "moderate" if volatility > 1 else "low"

st.write(f"""
The stock **{stock}** is currently showing a **{trend}**.

The average daily return is around **{avg_daily_return:.2f}%**, with **{volatility_level} volatility**.

Based on recent price patterns and model prediction, the market sentiment appears to be:
""")

if next_day_prediction > latest_close:
    st.success("📈 Bullish (Potential Upward Movement)")
elif next_day_prediction < latest_close:
    st.warning("📉 Bearish (Potential Downward Movement)")
else:
    st.info("➡️ Neutral (Sideways Movement)")


# ---------------- AUTO REFRESH AT END ----------------
if auto_refresh:
    st.sidebar.caption(f"Auto refreshing every {refresh_seconds} seconds")
    time.sleep(refresh_seconds)
    st.rerun()