import yfinance as yf
import pandas as pd

def fetch_financials(ticker_symbol: str):
    ticker = yf.Ticker(ticker_symbol)
    try:
        info = ticker.info
        revenue = info.get('totalRevenue')
        if revenue: revenue = revenue / 1_000_000
        
        # Robust 3-year FCF average
        free_cashflow = None
        try:
            cf = ticker.cashflow
            if 'Free Cash Flow' in cf.index:
                # Get up to the last 3 years of FCF data (excluding NaNs)
                fcf_series = cf.loc['Free Cash Flow'].dropna()
                if len(fcf_series) > 0:
                    # Take up to 3 most recent years (columns are usually sorted newest to oldest)
                    recent_fcfs = fcf_series.head(3)
                    # Average them and scale to millions
                    free_cashflow = recent_fcfs.mean() / 1_000_000
        except Exception:
            pass
            
        if free_cashflow is None:
            # Fallback to info object
            free_cashflow = info.get('freeCashflow')
            if free_cashflow: free_cashflow = free_cashflow / 1_000_000
        
        # Fallback to operating margin estimation if free cashflow isn't available
        op_margin = info.get('operatingMargins', 0.15) 
        tax_rate = 0.21
        
        total_cash = info.get('totalCash', 0)
        if total_cash: total_cash = total_cash / 1_000_000
        total_debt = info.get('totalDebt', 0)
        if total_debt: total_debt = total_debt / 1_000_000
        shares_out = info.get('sharesOutstanding')
        if shares_out: shares_out = shares_out / 1_000_000
        current_price = info.get('currentPrice')

        if not revenue or not current_price or not shares_out:
            return {"success": False, "error": "Missing core financial data (Revenue, Price, or Shares)"}

        return {
            "success": True,
            "revenue": revenue,
            "free_cashflow": free_cashflow,
            "operating_margin": op_margin,
            "tax_rate": tax_rate,
            "total_cash": total_cash,
            "total_debt": total_debt,
            "shares_outstanding": shares_out,
            "current_price": current_price,
            "short_name": info.get('shortName', ticker_symbol)
        }
    except Exception as e:
        return {"success": False, "error": str(e)}

def calculate_dcf(financials: dict, wacc: float, growth_rate: float, terminal_growth: float = 0.025, years: int = 5):
    projection = []
    revenue = financials['revenue']
    op_margin = financials['operating_margin']
    tax_rate = financials['tax_rate']
    
    # Use real FCF if available, otherwise estimate
    base_fcf = financials['free_cashflow'] 
    if base_fcf is None:
        op_income = revenue * op_margin
        tax = op_income * tax_rate
        base_fcf = op_income - tax

    current_fcf = base_fcf

    for year in range(1, years + 1):
        revenue = revenue * (1 + growth_rate)
        # Grow FCF directly by growth rate to simplify and be more accurate to actual base
        current_fcf = current_fcf * (1 + growth_rate)
        fcf = current_fcf 
        
        projection.append({
            "Year": year,
            "Revenue": revenue,
            "FCF": fcf,
            "Discount Factor": 1 / ((1 + wacc) ** year),
            "PV of FCF": fcf * (1 / ((1 + wacc) ** year))
        })
        
    df = pd.DataFrame(projection)
    pv_explicit = df['PV of FCF'].sum()
    
    final_fcf = df.iloc[-1]['FCF']
    if wacc <= terminal_growth:
        terminal_value = 0
    else:
        terminal_value = (final_fcf * (1 + terminal_growth)) / (wacc - terminal_growth)
        
    pv_terminal = terminal_value * df.iloc[-1]['Discount Factor']
    enterprise_value = pv_explicit + pv_terminal
    equity_value = enterprise_value + financials['total_cash'] - financials['total_debt']
    
    per_share_value = equity_value / financials['shares_outstanding'] if financials['shares_outstanding'] > 0 else 0
    
    return {
        "intrinsic_value_per_share": per_share_value,
        "enterprise_value": enterprise_value,
        "equity_value": equity_value,
        "current_price": financials['current_price'],
        "projection_df": df
    }
