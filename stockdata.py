import yfinance as yf
from datetime import datetime, timedelta

# Set ticker and date range
ticker = 'NVDA'
end_time = datetime.now()
start_time = end_time - timedelta(days=7)

# Download 1-minute data including pre/post-market
df = yf.download(
    tickers=ticker,
    start=start_time.strftime('%Y-%m-%d'),
    end=end_time.strftime('%Y-%m-%d'),
    interval='1m',
    prepost=True
)

# Save to CSV
df.to_csv('nvda_1min_last7days.csv')
print("Saved to nvda_1min_last7days.csv")
