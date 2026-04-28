# Integrated Finance Application: Value-Based Portfolio

An integrated Python application that unifies Discounted Cash Flow (DCF) Corporate Valuation, Markowitz Portfolio Optimization, and News Sentiment Analysis into a cohesive Streamlit pipeline.

## Project Goals
1. **Screen for Value**: Automatically assess a universe of stocks using DCF math (fetching financials via `yfinance`) to filter out overvalued assets.
2. **Optimize**: Feed the undervalued subset into an optimizer to calculate the covariance matrix, expected returns, and the Sharpe-maximizing weight allocations.
3. **Sentiment Overlay**: Fetch recent news articles for the final optimized portfolio and use NLP (VADER Sentiment) to flag holdings with significantly negative news.

## Instructions to Run

1. Make sure you have python 3 installed (preferably via `uv`).
2. Install dependencies:
   ```bash
   uv add streamlit yfinance scipy pandas numpy plotly vaderSentiment
   ```
3. Run the Streamlit app:
   ```bash
   uv run streamlit run app.py
   ```

## Data Sources
- **Financials, Historical Prices, and News**: [Yahoo Finance API](https://pypi.org/project/yfinance/) (via `yfinance` python library). This requires NO private API keys and is free for educational use.
- **NLP Sentiment**: `vaderSentiment` local library (lexicon and rule-based sentiment analysis tool specifically attuned to sentiments expressed in social media and headlines).

## AI Usage Disclosure
This project was constructed in collaboration with Anthropic/Google AI agents using the DRIVER framework.

---

## DRIVER Workflow Documentation

### `/driver:define`
**Goal**: Architecture and implementation plan.
**Decisions**:
- Use `streamlit` for the reactive UI to allow WACC adjustments to immediately flow down into the optimizer and sentiment feeds.
- Use `yfinance` to prevent the need for hardcoded private API keys (like NewsAPI or Edgar).
- Build modular engines: `dcf_engine.py`, `optimizer_engine.py`, and `sentiment_engine.py`.

### `/driver:evolve`
**Execution**:
- Developed `dcf_engine.py` to project 5-year FCF and calculate intrinsic values. Added a Margin of Safety variable.
- Developed `optimizer_engine.py` using `scipy.optimize` to minimize negative Sharpe Ratio. Added bounds (min/max weights) and constraints (weights sum to 1). Added logic to construct the Efficient Frontier.
- Developed `sentiment_engine.py` leveraging `vaderSentiment` on news summaries pulled dynamically from `yfinance.Ticker.news`.
- Connected all modules via `app.py`.

### `/driver:reflect`
**Validation**:
- Changing the WACC in the sidebar correctly drops stocks from the "Undervalued" table.
- The Optimizer successfully catches the updated list of stocks, recalculating covariance arrays and producing new Efficient Frontier plots.
- The Sentiment analyzer properly flags high-weight stocks experiencing negative press cycles.
- The entire pipeline is fully reactive.
