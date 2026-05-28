"""
timeser.py — trains a SimpleRNN on a daily closing-price series and
saves the model to rnn_price_predictor.h5.
"""

import os
import numpy as np
import pandas as pd
import tensorflow as tf
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler

# --- PARAMETERS ---
DATA_FILE   = os.environ.get("STOCK_CSV", "genmfuture.csv")  # override with env var
MODEL_OUT   = "rnn_price_predictor.h5"
WINDOW_SIZE = 10        # Number of past timesteps to use for prediction
EPOCHS      = 200
BATCH_SIZE  = 16

# --- LOAD & PREPROCESS DATA ---
df = pd.read_csv(DATA_FILE, parse_dates=['date'])
df = df.sort_values('date')
prices = df['price'].values.reshape(-1, 1)

# Normalize prices
scaler = MinMaxScaler()
scaled_prices = scaler.fit_transform(prices)

# --- CREATE SLIDING WINDOW SEQUENCES ---
def create_sequences(data, window_size):
    X, y = [], []
    for i in range(len(data) - window_size):
        X.append(data[i:i + window_size])
        y.append(data[i + window_size])
    return np.array(X), np.array(y)

X, y = create_sequences(scaled_prices, WINDOW_SIZE)

# --- TRAIN-TEST SPLIT ---
X_train, X_test, y_train, y_test = train_test_split(X, y, shuffle=False, test_size=0.2)

# --- BUILD RNN MODEL ---
model = tf.keras.Sequential([
    tf.keras.layers.SimpleRNN(50, activation='relu', input_shape=(WINDOW_SIZE, 1)),
    tf.keras.layers.Dense(1)
])

model.compile(optimizer='adam', loss='mse')

# --- TRAIN MODEL ---
history = model.fit(X_train, y_train, epochs=EPOCHS, batch_size=BATCH_SIZE, verbose=0)

# --- EVALUATE MODEL ---
loss = model.evaluate(X_test, y_test)
print(f'Test Loss: {loss:.6f}')

# --- PREDICT & INVERSE TRANSFORM ---
y_pred = model.predict(X_test)
y_pred_rescaled = scaler.inverse_transform(y_pred)
y_test_rescaled = scaler.inverse_transform(y_test)

# --- VISUALIZE RESULTS ---
plt.figure(figsize=(12, 6))
plt.plot(y_test_rescaled, label='Actual Price')
plt.plot(y_pred_rescaled, label='Predicted Price')
plt.title('Actual vs Predicted Prices')
plt.xlabel('Time Step')
plt.ylabel('Price')
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()

# --- SAVE MODEL ---
model.save(MODEL_OUT)
print(f"Model saved as '{MODEL_OUT}'")