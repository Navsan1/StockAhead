import yfinance as yf
import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression
from datetime import datetime, timedelta

def get_stock_data(symbol: str):
    """
    Fetches stock data for the last 20 years and predicts the next movement.
    """
    try:
        # Fetch data for the last 20 years
        stock = yf.Ticker(symbol)
        # Get 20y history. If 20y is not available, it returns max available.
        hist = stock.history(period="20y")
        
        if hist.empty:
            return None

        # Reset index to make Date a column
        hist = hist.reset_index()
        
        # Prepare data for graph (Date, Close)
        # Convert Timestamp to string for JSON serialization
        graph_data = []
        for index, row in hist.iterrows():
            graph_data.append({
                "date": row['Date'].strftime('%Y-%m-%d'),
                "price": round(row['Close'], 2)
            })

        # Prediction Logic (Simple Linear Regression on last 30 days for short-term trend)
        # We use the last 30 days to predict the immediate future trend.
        # Using 20 years for short term prediction might be too noisy/laggy.
        # Let's use the last 6 months (approx 126 trading days) for a medium term trend.
        
        recent_data = hist.tail(126).copy()
        recent_data['Day'] = np.arange(len(recent_data))
        
        X = recent_data[['Day']]
        y = recent_data['Close']
        
        model = LinearRegression()
        model.fit(X, y)
        
        # Predict next day
        next_day = np.array([[len(recent_data)]])
        prediction_price = model.predict(next_day)[0]
        last_close = y.iloc[-1]
        
        trend = "Increase" if prediction_price > last_close else "Decrease"
        
        return {
            "symbol": symbol.upper(),
            "current_price": round(last_close, 2),
            "prediction": trend,
            "predicted_price": round(prediction_price, 2),
            "history": graph_data
        }

    except Exception as e:
        print(f"Error fetching data for {symbol}: {e}")
        return None

def get_available_stocks():
    """
    Returns a list of popular stocks for the table.
    In a real app, this might come from a database or a larger list.
    """
    # A small list of tech and popular stocks
    stocks = [
        {"symbol": "AAPL", "name": "Apple Inc."},
        {"symbol": "MSFT", "name": "Microsoft Corporation"},
        {"symbol": "GOOGL", "name": "Alphabet Inc."},
        {"symbol": "AMZN", "name": "Amazon.com Inc."},
        {"symbol": "TSLA", "name": "Tesla Inc."},
        {"symbol": "NVDA", "name": "NVIDIA Corporation"},
        {"symbol": "META", "name": "Meta Platforms Inc."},
        {"symbol": "NFLX", "name": "Netflix Inc."},
        {"symbol": "AMD", "name": "Advanced Micro Devices, Inc."},
        {"symbol": "INTC", "name": "Intel Corporation"},
        {"symbol": "SPY", "name": "SPDR S&P 500 ETF Trust"},
        {"symbol": "IVV", "name": "iShares Core S&P 500 ETF"},
        {"symbol": "VOO", "name": "Vanguard S&P 500 ETF"},
        {"symbol": "QQQ", "name": "Invesco QQQ Trust"},
        {"symbol": "DIA", "name": "SPDR Dow Jones Industrial Average ETF Trust"},
        {"symbol": "JPM", "name": "JPMorgan Chase & Co."},
        {"symbol": "V", "name": "Visa Inc."},
        {"symbol": "JNJ", "name": "Johnson & Johnson"},
        {"symbol": "WMT", "name": "Walmart Inc."},
        {"symbol": "PG", "name": "Procter & Gamble Co."}
    ]
    return stocks
