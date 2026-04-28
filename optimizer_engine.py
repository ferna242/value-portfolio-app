import yfinance as yf
import numpy as np
import pandas as pd
from scipy.optimize import minimize

def fetch_historical_prices(tickers: list[str], lookback_years: float):
    period_map = {0.25: "3mo", 1.0: "1y", 3.0: "3y", 5.0: "5y"}
    period = period_map.get(lookback_years, "1y")
    data = yf.download(tickers, period=period)["Close"]
    if isinstance(data, pd.Series):
        data = data.to_frame(name=tickers[0])
    data.dropna(inplace=True)
    return data

def portfolio_performance(weights, mean_returns, cov_matrix):
    returns = np.sum(mean_returns * weights) * 252
    std = np.sqrt(np.dot(weights.T, np.dot(cov_matrix, weights))) * np.sqrt(252)
    return std, returns

def minimize_volatility(weights, mean_returns, cov_matrix):
    return portfolio_performance(weights, mean_returns, cov_matrix)[0]

def negative_sharpe_ratio(weights, mean_returns, cov_matrix, risk_free_rate):
    p_vol, p_ret = portfolio_performance(weights, mean_returns, cov_matrix)
    return -(p_ret - risk_free_rate) / p_vol

def optimize_portfolio(tickers, risk_free_rate=0.05, lookback=1.0, max_w=0.4):
    if len(tickers) < 2:
        return None # Cannot optimize less than 2
        
    data = fetch_historical_prices(tickers, lookback)
    if data.empty:
        return None
        
    returns = data.pct_change().dropna()
    mean_returns = returns.mean()
    cov_matrix = returns.cov()
    num_assets = len(tickers)
    
    constraints = ({'type': 'eq', 'fun': lambda x: np.sum(x) - 1})
    bounds = tuple((0.0, max_w) for _ in range(num_assets))
    
    # Optimize for Max Sharpe
    result = minimize(negative_sharpe_ratio, num_assets*[1./num_assets,], 
                      args=(mean_returns, cov_matrix, risk_free_rate),
                      method='SLSQP', bounds=bounds, constraints=constraints)
                      
    weights = result.x
    p_std, p_ret = portfolio_performance(weights, mean_returns, cov_matrix)
    sharpe = (p_ret - risk_free_rate) / p_std
    
    # Generate efficient frontier
    target_returns = np.linspace(mean_returns.min() * 252, mean_returns.max() * 252, 30)
    frontier = []
    for tr in target_returns:
        c = (
            {'type': 'eq', 'fun': lambda x: portfolio_performance(x, mean_returns, cov_matrix)[1] - tr},
            {'type': 'eq', 'fun': lambda x: np.sum(x) - 1}
        )
        res = minimize(minimize_volatility, num_assets*[1./num_assets,], args=(mean_returns, cov_matrix), method='SLSQP', bounds=bounds, constraints=c)
        if res.success:
            frontier.append({"volatility": res.fun, "return": tr})
            
    asset_stats = []
    for t in tickers:
        a_ret = mean_returns[t] * 252
        a_vol = returns[t].std() * np.sqrt(252)
        asset_stats.append({"ticker": t, "return": a_ret, "volatility": a_vol})
        
    min_var_pt = None
    if frontier:
        min_var_pt = min(frontier, key=lambda x: x["volatility"])
        
    return {
        "weights": {tickers[i]: weights[i] for i in range(num_assets)},
        "portfolio_return": p_ret,
        "portfolio_volatility": p_std,
        "sharpe_ratio": sharpe,
        "frontier": frontier,
        "asset_stats": asset_stats,
        "min_variance_portfolio": min_var_pt
    }
