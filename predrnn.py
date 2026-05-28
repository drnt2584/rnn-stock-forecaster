"""
predrnn.py — loads the trained RNN and forecasts the next 30 business
days, writing the result to forecast_output.csv.
"""

import os
from tensorflow.keras.models import load_model
import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler
from datetime import timedelta

DATA_FILE  = os.environ.get("STOCK_CSV", "genmfuture.csv")
MODEL_IN   = "rnn_price_predictor.h5"
OUT_FILE   = "forecast_output.csv"

# Load model
model = load_model(MODEL_IN)

# Load and preprocess the latest data
df = pd.read_csv(DATA_FILE, parse_dates=['date'])
df = df.sort_values('date')

# Filter last 3 months of data
last_date = df['date'].max()
three_months_ago = last_date - pd.DateOffset(months=3)
recent_df = df[df['date'] >= three_months_ago]

# Select features
features = recent_df[['price']].values

# Normalize
scaler = MinMaxScaler()
scaled_features = scaler.fit_transform(features)

WINDOW_SIZE = 10  # Must match training

# Get the last window
input_seq = scaled_features[-WINDOW_SIZE:]  # shape: (10, 5)
input_seq = input_seq.reshape(1, WINDOW_SIZE, scaled_features.shape[1])  # shape: (1, 10, 5)

future_steps = 30  # Predict next 30 days
predicted_prices = []
future_dates = []

current_seq = input_seq.copy()
last_known_date = df['date'].max()

from pandas.tseries.offsets import BDay  # Business Day offset

future_steps = 30
predicted_prices = []
future_dates = []

current_seq = input_seq.copy()
last_known_date = df['date'].max()
next_date = last_known_date

while len(predicted_prices) < future_steps:
    # Predict next price
    next_price_scaled = model.predict(current_seq)[0][0]

    # Create a dummy next input row (copy last row, replace price)
    next_input = current_seq[0, -1].copy()
    next_input[-1] = next_price_scaled

    # Append prediction
    predicted_prices.append(next_price_scaled)

    # Advance to next business day
    next_date += BDay(1)
    future_dates.append(next_date)

    # Update sequence
    current_seq = np.append(current_seq[:, 1:, :], [[next_input]], axis=1)


# Pad predictions to match scaler input shape
padded_preds = np.zeros((len(predicted_prices), scaled_features.shape[1]))
padded_preds[:, -1] = predicted_prices
predicted_prices_rescaled = scaler.inverse_transform(padded_preds)[:, -1]

import matplotlib.pyplot as plt

plt.figure(figsize=(12, 6))
plt.plot(df['date'], df['price'], label='Historical Price')
plt.plot(future_dates, predicted_prices_rescaled, label='Forecasted Price', linestyle='--')
plt.title('Price Forecast for Next 30 Days')
plt.xlabel('Date')
plt.ylabel('Price')
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()

forecast_df = pd.DataFrame({
    'date': future_dates,
    'predicted_price': predicted_prices_rescaled
})
forecast_df.to_csv(OUT_FILE, index=False)
print(f"Forecast saved to '{OUT_FILE}'")

plt.figure(figsize=(12, 6))
plt.plot(df['date'], df['price'], label='Historical Price')
plt.plot(df['date'][-10:], df['price'][-10:], color='black', linewidth=2, label='Recent Actuals')
plt.plot(future_dates, predicted_prices_rescaled, label='Forecasted Price', linestyle='--')
plt.title('Price Forecast for Next 30 Days')
plt.xlabel('Date')
plt.ylabel('Price')
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()
