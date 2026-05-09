import tomllib
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
import yfinance as yf
from openai import OpenAI


st.set_page_config(page_title="AI Finance Research Dashboard", layout="wide")

st.title("AI Finance Research Dashboard")

ticker = st.text_input("Enter a stock ticker", "AAPL").upper().strip()
years = st.slider("Select years of price history", 1, 10, 5)


def load_api_key():
    try:
        if "OPENAI_API_KEY" in st.secrets:
            return st.secrets["OPENAI_API_KEY"]
    except Exception:
        pass

    api_key_path = Path(__file__).parent / ".streamlit" / "api_key.toml"

    if not api_key_path.exists():
        return None

    with open(api_key_path, "rb") as file:
        config = tomllib.load(file)

    return config.get("OPENAI_API_KEY")


@st.cache_data(ttl=3600)
def load_price_data(selected_ticker, selected_years):
    stock = yf.Ticker(selected_ticker)
    data = stock.history(period=f"{selected_years}y", auto_adjust=True)

    if data.empty:
        return pd.DataFrame()

    data = data.reset_index()
    data["Date"] = pd.to_datetime(data["Date"]).dt.tz_localize(None)

    return data


@st.cache_data(ttl=3600)
def load_news(selected_ticker):
    stock = yf.Ticker(selected_ticker)
    raw_news = stock.news
    articles = []

    for item in raw_news[:10]:
        content = item.get("content", {})

        title = content.get("title") or item.get("title") or ""
        publisher = (
            content.get("provider", {}).get("displayName")
            or item.get("publisher")
            or "Unknown"
        )
        summary = content.get("summary") or item.get("summary") or ""
        link = (
            content.get("canonicalUrl", {}).get("url")
            or item.get("link")
            or ""
        )
        published_at = (
            content.get("pubDate")
            or item.get("providerPublishTime")
            or ""
        )

        if title:
            articles.append(
                {
                    "Title": title,
                    "Publisher": publisher,
                    "Summary": summary,
                    "Link": link,
                    "Published": published_at,
                }
            )

    return articles


def calculate_metrics(data):
    returns = data["Close"].pct_change().dropna()

    if returns.empty:
        return {
            "returns": returns,
            "annual_return": np.nan,
            "annual_volatility": np.nan,
            "sharpe_ratio": np.nan,
            "max_drawdown": np.nan,
            "total_return": np.nan,
        }

    annual_return = (1 + returns.mean()) ** 252 - 1
    annual_volatility = returns.std() * np.sqrt(252)
    sharpe_ratio = annual_return / annual_volatility if annual_volatility != 0 else np.nan

    cumulative_returns = (1 + returns).cumprod()
    running_max = cumulative_returns.cummax()
    drawdown = cumulative_returns / running_max - 1
    max_drawdown = drawdown.min()

    total_return = data["Close"].iloc[-1] / data["Close"].iloc[0] - 1

    return {
        "returns": returns,
        "annual_return": annual_return,
        "annual_volatility": annual_volatility,
        "sharpe_ratio": sharpe_ratio,
        "max_drawdown": max_drawdown,
        "total_return": total_return,
    }


def create_benchmark_comparison(stock_data, benchmark_data, selected_ticker):
    stock_prices = stock_data[["Date", "Close"]].rename(columns={"Close": selected_ticker})
    benchmark_prices = benchmark_data[["Date", "Close"]].rename(columns={"Close": "S&P 500"})

    comparison = pd.merge(stock_prices, benchmark_prices, on="Date", how="inner")

    if comparison.empty:
        return pd.DataFrame()

    comparison[selected_ticker] = comparison[selected_ticker] / comparison[selected_ticker].iloc[0] * 100
    comparison["S&P 500"] = comparison["S&P 500"] / comparison["S&P 500"].iloc[0] * 100

    comparison_long = comparison.melt(
        id_vars="Date",
        value_vars=[selected_ticker, "S&P 500"],
        var_name="Asset",
        value_name="Growth of $100",
    )

    return comparison_long


def create_news_summary(
    selected_ticker,
    articles,
    annual_return,
    annual_volatility,
    sharpe_ratio,
    max_drawdown,
    stock_total_return,
    benchmark_total_return,
    excess_return,
):
    api_key = load_api_key()

    if not api_key:
        return "API key not found. Create .streamlit/api_key.toml and add your OpenAI API key."

    client = OpenAI(api_key=api_key)

    article_text = ""

    for index, article in enumerate(articles[:8], start=1):
        title = article.get("Title", "")
        publisher = article.get("Publisher", "")
        summary = article.get("Summary", "")
        link = article.get("Link", "")

        article_text += f"Article {index}\n"
        article_text += f"Title: {title}\n"
        article_text += f"Publisher: {publisher}\n"
        article_text += f"Summary: {summary}\n"
        article_text += f"Link: {link}\n\n"

    prompt = f"""
You are creating an educational AI equity research dashboard.

Stock ticker:
{selected_ticker}

Recent articles collected automatically by the app:
{article_text}

Historical market metrics calculated by the app:
Annual return: {annual_return:.2%}
Annual volatility: {annual_volatility:.2%}
Sharpe ratio: {sharpe_ratio:.2f}
Maximum drawdown: {max_drawdown:.2%}
Total return over selected period: {stock_total_return:.2%}
S&P 500 total return over selected period: {benchmark_total_return:.2%}
Excess return versus S&P 500: {excess_return:.2%}

Write a complete equity research style news summary.

Use this exact format:

Overall news summary:
Write one short paragraph.

Main themes:
1. Write one clear theme.
2. Write one clear theme.
3. Write one clear theme.

Potential positive signals:
1. Write one clear positive signal.
2. Write one clear positive signal.

Potential risks:
1. Write one clear risk.
2. Write one clear risk.

Investor takeaway:
Write one short paragraph.

Rules:
Only use the articles and metrics provided.
Ignore articles that are not clearly related to the selected stock.
Do not mention unrelated companies unless they directly affect the selected stock.
Do not give financial advice.
Do not say buy, sell, or hold.
Do not leave any section incomplete.
Keep the full response under 450 words.
"""

    response = client.responses.create(
        model="gpt-5-mini",
        input=prompt,
        max_output_tokens=1200,
    )

    return response.output_text


if ticker:
    data = load_price_data(ticker, years)
    benchmark_data = load_price_data("SPY", years)

    if data.empty:
        st.error("No price data found. Check the ticker and try again.")
    else:
        stock_metrics = calculate_metrics(data)

        returns = stock_metrics["returns"]
        annual_return = stock_metrics["annual_return"]
        annual_volatility = stock_metrics["annual_volatility"]
        sharpe_ratio = stock_metrics["sharpe_ratio"]
        max_drawdown = stock_metrics["max_drawdown"]
        stock_total_return = stock_metrics["total_return"]

        st.subheader(f"Price chart for {ticker}")

        fig = px.line(data, x="Date", y="Close", title=f"{ticker} closing price")
        st.plotly_chart(fig, use_container_width=True)

        col1, col2, col3, col4 = st.columns(4)

        col1.metric("Annual return", f"{annual_return:.2%}")
        col2.metric("Annual volatility", f"{annual_volatility:.2%}")
        col3.metric("Sharpe ratio", f"{sharpe_ratio:.2f}")
        col4.metric("Maximum drawdown", f"{max_drawdown:.2%}")

        st.subheader("Basic risk summary")

        if annual_volatility > 0.35:
            volatility_summary = "This stock has high volatility, meaning its price has moved sharply over time."
        elif annual_volatility > 0.20:
            volatility_summary = "This stock has moderate volatility, meaning it has meaningful price movement but is not extremely unstable."
        else:
            volatility_summary = "This stock has relatively low volatility compared with more speculative stocks."

        if max_drawdown < -0.50:
            drawdown_summary = "The historical drawdown is large, which suggests investors have faced significant downside risk."
        elif max_drawdown < -0.30:
            drawdown_summary = "The historical drawdown is moderate to high, so downside risk should still be considered."
        else:
            drawdown_summary = "The historical drawdown is relatively controlled compared with more volatile stocks."

        st.write(volatility_summary)
        st.write(drawdown_summary)

        st.subheader("S&P 500 benchmark comparison")

        if benchmark_data.empty:
            st.warning("Benchmark data could not be loaded.")
            benchmark_total_return = np.nan
            benchmark_annual_volatility = np.nan
            excess_return = np.nan
        else:
            benchmark_metrics = calculate_metrics(benchmark_data)
            benchmark_total_return = benchmark_metrics["total_return"]
            benchmark_annual_volatility = benchmark_metrics["annual_volatility"]
            excess_return = stock_total_return - benchmark_total_return

            comparison_long = create_benchmark_comparison(data, benchmark_data, ticker)

            if comparison_long.empty:
                st.warning("Could not create benchmark comparison.")
            else:
                fig_benchmark = px.line(
                    comparison_long,
                    x="Date",
                    y="Growth of $100",
                    color="Asset",
                    title=f"Growth of $100 investment: {ticker} versus S&P 500",
                )
                st.plotly_chart(fig_benchmark, use_container_width=True)

                bench_col1, bench_col2, bench_col3, bench_col4 = st.columns(4)

                bench_col1.metric(f"{ticker} total return", f"{stock_total_return:.2%}")
                bench_col2.metric("S&P 500 total return", f"{benchmark_total_return:.2%}")
                bench_col3.metric("Excess return", f"{excess_return:.2%}")
                bench_col4.metric("S&P 500 volatility", f"{benchmark_annual_volatility:.2%}")

                if excess_return > 0 and annual_volatility > benchmark_annual_volatility:
                    benchmark_summary = f"{ticker} outperformed the S&P 500 over the selected period, but it also carried higher volatility."
                elif excess_return > 0 and annual_volatility <= benchmark_annual_volatility:
                    benchmark_summary = f"{ticker} outperformed the S&P 500 over the selected period while showing similar or lower volatility."
                elif excess_return <= 0 and annual_volatility > benchmark_annual_volatility:
                    benchmark_summary = f"{ticker} underperformed the S&P 500 over the selected period and carried higher volatility."
                else:
                    benchmark_summary = f"{ticker} underperformed the S&P 500 over the selected period, but its volatility was similar to or lower than the benchmark."

                st.write(benchmark_summary)

        st.subheader("Return distribution")

        fig_returns = px.histogram(
            returns,
            nbins=50,
            title=f"{ticker} daily return distribution",
        )
        st.plotly_chart(fig_returns, use_container_width=True)

        st.subheader("Recent news articles")

        articles = load_news(ticker)

        if len(articles) == 0:
            st.warning("No recent news articles found for this ticker.")
        else:
            news_table = pd.DataFrame(articles)
            st.dataframe(
                news_table[["Title", "Publisher", "Summary", "Link"]],
                use_container_width=True,
            )

            if st.button("Generate AI news summary"):
                with st.spinner("Generating AI summary..."):
                    summary = create_news_summary(
                        ticker,
                        articles,
                        annual_return,
                        annual_volatility,
                        sharpe_ratio,
                        max_drawdown,
                        stock_total_return,
                        benchmark_total_return,
                        excess_return,
                    )

                st.subheader("AI generated news summary")
                st.write(summary)

        st.subheader("Recent price data")
        st.dataframe(data.tail(10), use_container_width=True)