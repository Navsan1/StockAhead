import React, { useState } from 'react';
import { Search, TrendingUp } from 'lucide-react';

const StockTable = ({ stocks, onSelectStock, selectedStock }) => {
    const [searchTerm, setSearchTerm] = useState('');

    const filteredStocks = stocks.filter(stock =>
        stock.symbol.toLowerCase().includes(searchTerm.toLowerCase()) ||
        stock.name.toLowerCase().includes(searchTerm.toLowerCase())
    );

    return (
        <div className="glass-panel rounded-2xl overflow-hidden flex flex-col h-[600px]">
            <div className="p-4 border-b border-white/5 bg-slate-800/30">
                <div className="relative">
                    <Search className="absolute left-3 top-1/2 -translate-y-1/2 w-4 h-4 text-slate-400" />
                    <input
                        type="text"
                        placeholder="Search stocks..."
                        className="w-full pl-10 pr-4 py-2 bg-slate-900/50 text-white rounded-xl border border-white/10 focus:outline-none focus:border-blue-500/50 focus:ring-1 focus:ring-blue-500/50 transition-all placeholder:text-slate-500"
                        value={searchTerm}
                        onChange={(e) => setSearchTerm(e.target.value)}
                    />
                </div>
            </div>

            <div className="overflow-y-auto flex-1 custom-scrollbar p-2 space-y-1">
                {filteredStocks.map((stock) => (
                    <button
                        key={stock.symbol}
                        onClick={() => onSelectStock(stock.symbol)}
                        className={`w-full text-left p-3 rounded-xl transition-all flex items-center justify-between group ${selectedStock === stock.symbol
                                ? 'bg-blue-500/20 border border-blue-500/30 shadow-lg shadow-blue-500/10'
                                : 'hover:bg-white/5 border border-transparent hover:border-white/5'
                            }`}
                    >
                        <div>
                            <div className="flex items-center gap-2">
                                <span className={`font-bold ${selectedStock === stock.symbol ? 'text-blue-400' : 'text-white'}`}>
                                    {stock.symbol}
                                </span>
                                {selectedStock === stock.symbol && (
                                    <span className="flex h-2 w-2 rounded-full bg-blue-400 animate-pulse"></span>
                                )}
                            </div>
                            <div className="text-xs text-slate-400 truncate max-w-[180px] group-hover:text-slate-300 transition-colors">
                                {stock.name}
                            </div>
                        </div>
                        <div className={`p-2 rounded-lg ${selectedStock === stock.symbol ? 'bg-blue-500/20 text-blue-400' : 'bg-slate-800/50 text-slate-500 group-hover:text-slate-300'}`}>
                            <TrendingUp className="w-4 h-4" />
                        </div>
                    </button>
                ))}

                {filteredStocks.length === 0 && (
                    <div className="text-center py-8 text-slate-500">
                        No stocks found
                    </div>
                )}
            </div>
        </div>
    );
};

export default StockTable;
