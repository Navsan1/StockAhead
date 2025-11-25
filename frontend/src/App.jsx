import React, { useState, useEffect } from 'react';
import axios from 'axios';
import StockChart from './components/StockChart';
import StockTable from './components/StockTable';
import { LayoutDashboard, TrendingUp, Activity, Search } from 'lucide-react';

function App() {
  const [stocks, setStocks] = useState([]);
  const [selectedStock, setSelectedStock] = useState(null);
  const [stockData, setStockData] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState(null);

  useEffect(() => {
    // Fetch available stocks
    axios.get('http://localhost:8000/api/stocks')
      .then(response => {
        setStocks(response.data);
      })
      .catch(err => {
        console.error("Error fetching stocks:", err);
        setError("Failed to load stocks. Is the backend running?");
      });
  }, []);

  const handleSelectStock = async (symbol) => {
    setLoading(true);
    setError(null);
    setSelectedStock(symbol);
    setStockData(null);

    try {
      const response = await axios.get(`http://localhost:8000/api/stock/${symbol}`);
      setStockData(response.data);
    } catch (err) {
      console.error("Error fetching stock data:", err);
      setError(`Failed to fetch data for ${symbol}.`);
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="flex min-h-screen text-slate-50 font-sans selection:bg-blue-500/30">
      {/* Sidebar */}
      <aside className="w-20 lg:w-64 glass-panel fixed h-full z-20 hidden md:flex flex-col border-r border-white/10">
        <div className="p-6 flex items-center gap-3">
          <div className="w-8 h-8 rounded-lg bg-gradient-to-br from-blue-400 to-emerald-400 flex items-center justify-center shadow-lg shadow-blue-500/20">
            <TrendingUp className="w-5 h-5 text-slate-900" />
          </div>
          <span className="text-xl font-bold tracking-tight hidden lg:block text-gradient">
            StockAhead
          </span>
        </div>

        <nav className="mt-8 px-4 space-y-2">
          <a href="#" className="flex items-center gap-3 px-4 py-3 rounded-xl bg-blue-500/10 text-blue-400 border border-blue-500/20 transition-all">
            <LayoutDashboard className="w-5 h-5" />
            <span className="hidden lg:block font-medium">Dashboard</span>
          </a>
          <a href="#" className="flex items-center gap-3 px-4 py-3 rounded-xl text-slate-400 hover:bg-white/5 hover:text-slate-200 transition-all">
            <Activity className="w-5 h-5" />
            <span className="hidden lg:block font-medium">Market Analysis</span>
          </a>
        </nav>
      </aside>

      {/* Main Content */}
      <main className="flex-1 md:ml-20 lg:ml-64 p-4 lg:p-8 overflow-x-hidden">
        <header className="mb-8 md:hidden flex items-center justify-between glass-panel p-4 rounded-xl">
          <div className="flex items-center gap-3">
            <div className="w-8 h-8 rounded-lg bg-gradient-to-br from-blue-400 to-emerald-400 flex items-center justify-center">
              <TrendingUp className="w-5 h-5 text-slate-900" />
            </div>
            <span className="text-xl font-bold text-gradient">StockAhead</span>
          </div>
        </header>

        <div className="max-w-7xl mx-auto grid grid-cols-1 lg:grid-cols-12 gap-6">
          {/* Left Column: Stock List */}
          <div className="lg:col-span-4 xl:col-span-3 space-y-6">
            <StockTable stocks={stocks} onSelectStock={handleSelectStock} selectedStock={selectedStock} />
          </div>

          {/* Right Column: Analysis & Graph */}
          <div className="lg:col-span-8 xl:col-span-9 space-y-6">
            {error && (
              <div className="glass-panel border-red-500/30 bg-red-500/10 text-red-400 p-4 rounded-xl flex items-center gap-3 animate-fade-in">
                <Activity className="w-5 h-5" />
                {error}
              </div>
            )}

            {loading && (
              <div className="h-[500px] glass-panel rounded-2xl flex flex-col justify-center items-center animate-pulse">
                <div className="w-12 h-12 border-4 border-blue-500/30 border-t-blue-500 rounded-full animate-spin mb-4"></div>
                <p className="text-slate-400 font-medium">Analyzing market data...</p>
              </div>
            )}

            {!loading && stockData && (
              <div className="space-y-6 animate-fade-in">
                {/* Prediction Cards */}
                <div className="grid grid-cols-1 md:grid-cols-3 gap-4">
                  <div className="glass-card p-6 rounded-2xl relative overflow-hidden group">
                    <div className="absolute top-0 right-0 p-4 opacity-10 group-hover:opacity-20 transition-opacity">
                      <Activity className="w-16 h-16 text-white" />
                    </div>
                    <h3 className="text-slate-400 text-xs font-bold uppercase tracking-wider mb-1">Current Price</h3>
                    <p className="text-3xl font-bold text-white">${stockData.current_price}</p>
                  </div>

                  <div className="glass-card p-6 rounded-2xl relative overflow-hidden">
                    <div className={`absolute inset-0 opacity-5 ${stockData.prediction === 'Increase' ? 'bg-emerald-500' : 'bg-rose-500'}`}></div>
                    <h3 className="text-slate-400 text-xs font-bold uppercase tracking-wider mb-1">Prediction (Next Day)</h3>
                    <div className="flex items-center gap-2">
                      <p className={`text-3xl font-bold ${stockData.prediction === 'Increase' ? 'text-emerald-400' : 'text-rose-400'}`}>
                        {stockData.prediction}
                      </p>
                      {stockData.prediction === 'Increase' ? (
                        <TrendingUp className="w-6 h-6 text-emerald-400" />
                      ) : (
                        <TrendingUp className="w-6 h-6 text-rose-400 rotate-180" />
                      )}
                    </div>
                  </div>

                  <div className="glass-card p-6 rounded-2xl">
                    <h3 className="text-slate-400 text-xs font-bold uppercase tracking-wider mb-1">Predicted Price</h3>
                    <p className="text-3xl font-bold text-blue-400">${stockData.predicted_price}</p>
                  </div>
                </div>

                {/* Graph */}
                <StockChart data={stockData.history} symbol={stockData.symbol} />
              </div>
            )}

            {!loading && !stockData && !error && (
              <div className="h-[500px] glass-panel rounded-2xl flex flex-col justify-center items-center text-center p-8 border-dashed border-2 border-slate-700/50">
                <div className="w-20 h-20 bg-slate-800/50 rounded-full flex items-center justify-center mb-4">
                  <Search className="w-8 h-8 text-slate-500" />
                </div>
                <h3 className="text-xl font-bold text-slate-300 mb-2">Select a Stock</h3>
                <p className="text-slate-500 max-w-md">
                  Choose a stock from the list to view its historical performance and AI-powered price prediction.
                </p>
              </div>
            )}
          </div>
        </div>
      </main>
    </div>
  );
}

export default App;
