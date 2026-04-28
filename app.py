import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from dcf_engine import fetch_financials, calculate_dcf
from optimizer_engine import optimize_portfolio
import sentiment_engine
import importlib
importlib.reload(sentiment_engine)
from sentiment_engine import analyze_sentiment

st.set_page_config(page_title="Value-Based Portfolio App", layout="wide", page_icon="📈")

# --- CUSTOM CSS ---
st.markdown("""
<style>
    /* Global Background and Typography */
    .stApp {
        background-color: #0e1117;
        font-family: 'Inter', sans-serif;
    }
    
    /* Sleek Headers */
    h1, h2, h3 {
        color: #f8fafc !important;
        font-weight: 600 !important;
    }
    
    h2 {
        border-bottom: 2px solid #3b82f6;
        padding-bottom: 0.5rem;
        margin-top: 2rem;
    }
    
    /* Metric Cards */
    [data-testid="stMetricValue"] {
        font-size: 2rem !important;
        color: #22c55e !important;
        font-weight: 700;
    }
    [data-testid="stMetricLabel"] {
        font-size: 1rem !important;
        color: #94a3b8 !important;
        text-transform: uppercase;
        letter-spacing: 1px;
    }
    div[data-testid="metric-container"] {
        background-color: #1e293b;
        border: 1px solid #334155;
        border-radius: 10px;
        padding: 1.5rem;
        box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.1), 0 2px 4px -1px rgba(0, 0, 0, 0.06);
    }
    
    /* Sidebar styling */
    [data-testid="stSidebar"] {
        background-color: #0f172a;
        border-right: 1px solid #1e293b;
    }
    
    /* Dataframes */
    .dataframe {
        border: 1px solid #334155 !important;
        border-radius: 8px !important;
    }
</style>
""", unsafe_allow_html=True)

col_logo, col_title = st.columns([1, 8])
with col_logo:
    st.image("/Users/vijayfernando/.gemini/antigravity/brain/92ba25eb-1e31-4146-8fc4-dc4a72fb4bdf/value_portfolio_logo_1777313122860.png", width=100)
with col_title:
    st.title("Integrated Finance Application")
    st.caption("✨ *Developed by Rohan Fernando*")
    
st.markdown("Combines **DCF Valuation**, **Markowitz Optimization**, and **News Sentiment Analysis** into a cohesive pipeline.")

# Sidebar Controls
st.sidebar.header("Global Parameters")

st.sidebar.subheader("1. DCF Parameters")
wacc = st.sidebar.slider("WACC (Discount Rate)", 0.01, 0.20, 0.08, 0.01, help="Weighted Average Cost of Capital. The rate used to discount future cash flows back to their present value. Higher WACC lowers valuations.")
growth_rate = st.sidebar.slider("Projected Growth Rate", 0.00, 0.30, 0.05, 0.01, help="The estimated annual growth rate of the company's free cash flow over the 5-year projection period.")
margin_of_safety = st.sidebar.slider("Required Margin of Safety", 0.0, 0.50, 0.00, 0.05, help="A risk buffer. Only stocks whose current price is this percentage below their calculated intrinsic value will be passed into the optimizer.")

st.sidebar.subheader("2. Optimization Parameters")
risk_free_rate = st.sidebar.slider("Risk-Free Rate", 0.0, 0.10, 0.04, 0.01, help="The theoretical rate of return of an investment with zero risk, typically represented by government treasury yields.")
lookback_years = st.sidebar.selectbox("Historical Lookback", [0.25, 1.0, 3.0, 5.0], index=1, help="The historical timeframe used to calculate price covariance and expected returns for the optimizer. Longer lookbacks are more conservative.")
max_weight = st.sidebar.slider("Max Weight per Asset", 0.1, 1.0, 0.4, 0.05, help="The maximum percentage allocation allowed for any single stock in the optimized portfolio to ensure diversification.")

st.sidebar.subheader("3. Sentiment Parameters")
days_lookback = st.sidebar.slider("News Lookback (Days)", 7, 90, 30, 7, help="The number of days into the past to scan for relevant news articles.")
newsapi_key = st.sidebar.text_input("NewsAPI Key (Optional)", type="password", help="If provided, fetches from NewsAPI. Otherwise, falls back to Google News RSS.")

# Input
default_tickers = "AAPL, MSFT, TSLA, JNJ, XOM, NVDA, META, GOOGL"
ticker_input = st.text_input("Enter Ticker Universe (comma separated):", value=default_tickers)
tickers = [t.strip().upper() for t in ticker_input.split(",") if t.strip()]

if st.button("Run Full Pipeline"):
    if not tickers:
        st.error("Please enter at least one ticker.")
        st.stop()
        
    st.markdown("---")
    
    # -----------------------------------------------------------------
    # STEP 1: DCF VALUATION
    # -----------------------------------------------------------------
    st.header("Step 1: DCF Valuation Screen")
    
    with st.spinner("Fetching financials and running DCF models..."):
        dcf_results = []
        raw_financials = {}
        for t in tickers:
            fins = fetch_financials(t)
            if fins['success']:
                raw_financials[t] = fins
                res = calculate_dcf(fins, wacc, growth_rate)
                
                iv = res['intrinsic_value_per_share']
                cp = res['current_price']
                
                # Check undervaluation condition
                mos_price = iv * (1 - margin_of_safety)
                is_undervalued = cp < mos_price
                
                dcf_results.append({
                    "Ticker": t,
                    "Current Price": cp,
                    "Intrinsic Value": iv,
                    "Margin of Safety Price": mos_price,
                    "Status": "Undervalued" if is_undervalued else "Overvalued"
                })
        
        if not dcf_results:
            st.error("Could not fetch data for any tickers.")
            st.stop()
            
        dcf_df = pd.DataFrame(dcf_results)
        
        # Color coding logic
        def color_status(val):
            color = 'green' if val == 'Undervalued' else 'red'
            return f'color: {color}'
            
        st.dataframe(dcf_df.style.map(color_status, subset=['Status']), hide_index=True, use_container_width=True)
        
        undervalued_tickers = dcf_df[dcf_df['Status'] == 'Undervalued']['Ticker'].tolist()
        st.success(f"{len(undervalued_tickers)} out of {len(tickers)} stocks passed the valuation screen.")
        
        st.subheader("Sensitivity Analysis")
        sens_ticker = st.selectbox("Select Ticker for Sensitivity Analysis:", tickers)
        if sens_ticker in raw_financials:
            wacc_range = [0.06, 0.07, 0.08, 0.09, 0.10, 0.11, 0.12]
            growth_range = [0.02, 0.04, 0.06, 0.08, 0.10]
            sens_matrix = []
            cp = raw_financials[sens_ticker]['current_price']
            
            for w in wacc_range:
                row = {"WACC": f"{w*100:.1f}%"}
                for g in growth_range:
                    val = calculate_dcf(raw_financials[sens_ticker], w, g)['intrinsic_value_per_share']
                    row[f"{g*100:.1f}% Growth"] = val
                sens_matrix.append(row)
            
            sens_df = pd.DataFrame(sens_matrix).set_index("WACC")
            
            def highlight_undervalued(val):
                try:
                    if isinstance(val, (int, float)):
                        if val > cp: return 'background-color: rgba(34, 197, 94, 0.3); color: white'
                    else:
                        num_val = float(str(val).replace('$', '').replace(',', ''))
                        if num_val > cp: return 'background-color: rgba(34, 197, 94, 0.3); color: white'
                except: pass
                return ''
                
            st.write(f"Current Price: **${cp:.2f}**")
            st.dataframe(sens_df.style.map(highlight_undervalued), use_container_width=True)
        
    if len(undervalued_tickers) < 2:
        st.warning("Need at least 2 undervalued stocks to run optimization. Try lowering the Margin of Safety or WACC.")
        st.stop()
        
    st.markdown("---")
    
    # -----------------------------------------------------------------
    # STEP 2: PORTFOLIO OPTIMIZATION
    # -----------------------------------------------------------------
    st.header("Step 2: Portfolio Optimization (Max Sharpe)")
    
    with st.spinner("Fetching historical prices and optimizing portfolio..."):
        opt_res = optimize_portfolio(undervalued_tickers, risk_free_rate, lookback_years, max_weight)
        
        if not opt_res:
            st.error("Optimization failed.")
            st.stop()
            
        col1, col2, col3 = st.columns(3)
        col1.metric("Expected Annual Return", f"{opt_res['portfolio_return']*100:.2f}%")
        col2.metric("Portfolio Volatility (Risk)", f"{opt_res['portfolio_volatility']*100:.2f}%")
        col3.metric("Sharpe Ratio", f"{opt_res['sharpe_ratio']:.2f}")
        
        col_charts1, col_charts2 = st.columns(2)
        
        # Weights Chart
        weights_df = pd.DataFrame(list(opt_res['weights'].items()), columns=['Ticker', 'Weight'])
        weights_df = weights_df[weights_df['Weight'] > 0.001].sort_values('Weight', ascending=True)
        fig_weights = px.bar(weights_df, x='Weight', y='Ticker', orientation='h', title="Optimal Portfolio Weights", template="plotly_dark", color_discrete_sequence=['#3b82f6'])
        fig_weights.update_layout(xaxis_tickformat='.1%', plot_bgcolor='rgba(0,0,0,0)', paper_bgcolor='rgba(0,0,0,0)')
        col_charts1.plotly_chart(fig_weights, use_container_width=True)
        
        # Efficient Frontier Chart
        frontier_df = pd.DataFrame(opt_res['frontier'])
        assets_df = pd.DataFrame(opt_res['asset_stats'])
        
        fig_eff = go.Figure()
        # Add assets
        fig_eff.add_trace(go.Scatter(x=assets_df['volatility'], y=assets_df['return'], 
                                     mode='markers+text', text=assets_df['ticker'], textposition="top center",
                                     name='Assets', marker=dict(color='#94a3b8')))
        # Add frontier
        fig_eff.add_trace(go.Scatter(x=frontier_df['volatility'], y=frontier_df['return'], 
                                     mode='lines', name='Efficient Frontier', line=dict(color='#3b82f6', width=3)))
        # Add Optimal Point
        fig_eff.add_trace(go.Scatter(x=[opt_res['portfolio_volatility']], y=[opt_res['portfolio_return']], 
                                     mode='markers', marker=dict(symbol='star', size=16, color='#22c55e', line=dict(width=1, color='white')), name='Optimal Portfolio'))
        # Add Min Variance Point
        min_var = opt_res.get('min_variance_portfolio')
        if min_var:
            fig_eff.add_trace(go.Scatter(x=[min_var['volatility']], y=[min_var['return']], 
                                         mode='markers', marker=dict(symbol='triangle-down', size=14, color='#f59e0b', line=dict(width=1, color='white')), name='Min Variance'))
                                     
        fig_eff.update_layout(title="Efficient Frontier", xaxis_title="Volatility (Risk)", yaxis_title="Expected Return", 
                              xaxis_tickformat='.1%', yaxis_tickformat='.1%', template="plotly_dark",
                              plot_bgcolor='rgba(0,0,0,0)', paper_bgcolor='rgba(0,0,0,0)')
        col_charts2.plotly_chart(fig_eff, use_container_width=True)
        
        final_holdings = weights_df['Ticker'].tolist()

    st.markdown("---")

    # -----------------------------------------------------------------
    # STEP 3: SENTIMENT OVERLAY
    # -----------------------------------------------------------------
    st.header("Step 3: News Sentiment Overlay")
    st.write("Fetching recent headlines and performing NLP sentiment scoring (VADER) on final holdings...")
    
    with st.spinner("Analyzing news sentiment..."):
        # Force reload by modifying app.py slightly
        sent_res = analyze_sentiment(final_holdings, days_lookback, newsapi_key=newsapi_key)
        
        sent_data = []
        warnings = []
        for ticker in final_holdings:
            data = sent_res.get(ticker, {"score": 0, "status": "Neutral", "articles": 0})
            weight = opt_res['weights'].get(ticker, 0)
            
            sent_data.append({
                "Ticker": ticker,
                "Weight": f"{weight*100:.1f}%",
                "Sentiment Score": round(data['score'], 3),
                "Status": data['status'],
                "Articles Analyzed": data['articles']
            })
            
            if data['score'] < -0.3 and weight > 0.0:
                warnings.append(f"**{ticker}** has a highly negative sentiment score ({data['score']:.2f}) and holds {weight*100:.1f}% of the portfolio.")
                
        sent_df = pd.DataFrame(sent_data)
        
        if warnings:
            st.error("⚠️ **Risk Warnings Detected!**")
            for w in warnings:
                st.write(w)
        else:
            st.success("✅ No significant sentiment risk warnings for major holdings.")
            
        def color_sent(val):
            if val == 'Positive': return 'color: green'
            elif val == 'Negative': return 'color: red'
            return 'color: gray'
            
        st.dataframe(sent_df.style.map(color_sent, subset=['Status']), hide_index=True, use_container_width=True)
        
        # Sentiment Trend Visualization (Bar chart)
        fig_sent = px.bar(sent_df, x='Ticker', y='Sentiment Score', color='Status', 
                          color_discrete_map={'Positive':'#22c55e', 'Neutral':'#94a3b8', 'Negative':'#ef4444'},
                          title="Portfolio Sentiment Breakdown", template="plotly_dark")
        fig_sent.update_layout(plot_bgcolor='rgba(0,0,0,0)', paper_bgcolor='rgba(0,0,0,0)')
        st.plotly_chart(fig_sent, use_container_width=True)
        
        # Display Headlines
        st.subheader("Recent Headlines for Holdings")
        for ticker in final_holdings:
            data = sent_res.get(ticker, {})
            headlines = data.get("headlines", [])
            if headlines:
                with st.expander(f"{ticker} Headlines (Average Score: {data.get('score', 0):.2f})"):
                    for h in headlines:
                        st.write(f"- {h['title']} *(Score: {h['score']:.2f})*")
            else:
                with st.expander(f"{ticker} Headlines"):
                    st.write("No recent news available.")

    st.markdown("---")
    
    # -----------------------------------------------------------------
    # STEP 4: CROSS-COMPONENT SUMMARY
    # -----------------------------------------------------------------
    st.header("Step 4: Cross-Component Summary")
    
    total_articles = sum(d.get('Articles Analyzed', 0) for d in sent_data)
    st.info(f"**Reactivity Demo**: By adjusting the WACC to **{wacc*100:.1f}%** and the Margin of Safety to **{margin_of_safety*100:.1f}%**, the DCF Valuation screened **{len(undervalued_tickers)} out of {len(tickers)}** stocks as undervalued. This newly filtered universe was automatically piped into the Optimizer, which instantly calculated a **{len(final_holdings)}-asset** portfolio maximizing the Sharpe Ratio (**{opt_res['sharpe_ratio']:.2f}**). Finally, the Sentiment Overlay reacted to the new portfolio by fetching **{total_articles}** recent headlines specifically targeting the optimal holdings, scanning for NLP risk flags.")
    
    st.caption("**Limitations Note**: The Sharpe Ratio may appear elevated due to the 1-year historical lookback capturing an unusually strong return period. A longer lookback window (e.g., 3-5 years) would produce more conservative optimization estimates.")


