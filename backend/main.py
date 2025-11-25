from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from backend.model import get_stock_data, get_available_stocks

app = FastAPI()

# Configure CORS
origins = [
    "http://localhost:5173",  # Vite default port
    "http://127.0.0.1:5173",
    "http://localhost:5174",
]

app.add_middleware(
    CORSMiddleware,
    allow_origins=origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.get("/")
def read_root():
    return {"message": "StockAhead API is running"}

@app.get("/api/stocks")
def get_stocks():
    """Returns the list of available stocks."""
    return get_available_stocks()

@app.get("/api/stock/{symbol}")
def get_stock_details(symbol: str):
    """Returns stock history and prediction."""
    data = get_stock_data(symbol)
    if not data:
        raise HTTPException(status_code=404, detail="Stock not found or data unavailable")
    return data
