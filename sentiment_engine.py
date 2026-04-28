import requests
import feedparser
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
from datetime import datetime, timedelta

def get_company_name(ticker: str) -> str:
    # A simple static mapping for the default universe to ensure clean news searches
    mapping = {
        "AAPL": "Apple",
        "MSFT": "Microsoft",
        "TSLA": "Tesla",
        "JNJ": "Johnson Johnson",
        "XOM": "Exxon",
        "NVDA": "Nvidia",
        "META": "Meta",
        "GOOGL": "Alphabet Google"
    }
    return mapping.get(ticker.upper(), ticker)

def analyze_sentiment(tickers: list[str], days_lookback: int = 30, newsapi_key: str = ""):
    analyzer = SentimentIntensityAnalyzer()
    sentiment_results = {}
    
    for ticker in tickers:
        company_name = get_company_name(ticker)
        articles_data = []
        
        try:
            use_rss = True
            
            # 1. Try NewsAPI if key provided
            if newsapi_key.strip():
                url = f"https://newsapi.org/v2/everything?q={company_name}&language=en&sortBy=publishedAt&apiKey={newsapi_key}"
                response = requests.get(url)
                if response.status_code == 200:
                    data = response.json()
                    articles = data.get("articles", [])
                    for a in articles[:10]: # Analyze up to 10 recent
                        articles_data.append({
                            "title": a.get("title", ""),
                            "summary": a.get("description", "")
                        })
                    use_rss = False
            
            # 2. Fallback to Google News RSS
            if use_rss:
                # Format: https://news.google.com/rss/search?q={company_name}+stock&hl=en-US&gl=US&ceid=US:en
                query = f"{company_name} stock".replace(" ", "+")
                rss_url = f"https://news.google.com/rss/search?q={query}&hl=en-US&gl=US&ceid=US:en"
                feed = feedparser.parse(rss_url)
                for entry in feed.entries[:10]:
                    articles_data.append({
                        "title": entry.get("title", ""),
                        "summary": entry.get("description", "")
                    })
            
            # Process text and score
            scores = []
            headlines = []
            for item in articles_data:
                title = item.get("title", "")
                summary = item.get("summary", "")
                if title:
                    text = f"{title}. {summary}"
                    vs = analyzer.polarity_scores(text)
                    score = vs['compound']
                    scores.append(score)
                    headlines.append({"title": title, "score": score})
            
            if scores:
                avg_score = sum(scores) / len(scores)
                
                if avg_score >= 0.05: status = "Positive"
                elif avg_score <= -0.05: status = "Negative"
                else: status = "Neutral"
                    
                sentiment_results[ticker] = {
                    "score": avg_score,
                    "status": status,
                    "articles": len(scores),
                    "headlines": headlines[:3]
                }
            else:
                sentiment_results[ticker] = {"score": 0, "status": "Neutral", "articles": 0, "headlines": []}
                
        except Exception as e:
            sentiment_results[ticker] = {"score": 0, "status": "Error", "articles": 0, "headlines": []}
            
    return sentiment_results
