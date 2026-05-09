# AI Finance Research Dashboard

An interactive equity research dashboard built with Python and Streamlit. The app combines stock market data, risk metrics, S&P 500 benchmark comparison, recent company news, and AI research summaries.

## Project overview

This project was created as a finance and AI portfolio project. Users can enter a stock ticker and generate a dashboard that helps analyse the stock's historical performance, risk profile, benchmark performance, and recent news context.

The dashboard is designed for educational and portfolio purposes only. It does not provide financial advice.

## Features

1. Search for listed companies by ticker
2. View historical stock price data
3. Calculate annual return, annual volatility, Sharpe ratio, and maximum drawdown
4. Compare stock performance against the S&P 500
5. Display recent company news articles
6. Generate an AI equity research style summary using the OpenAI API
7. Show recent price data in a table

## Tools used

1. Python
2. Streamlit
3. Pandas
4. NumPy
5. Plotly
6. yfinance
7. OpenAI API

## How it works

The app collects historical stock price data using yfinance. It then calculates key return and risk metrics, compares the selected stock against the S&P 500, and displays recent company news.

The AI summary feature uses the collected news articles and calculated metrics to generate a concise equity research style summary. The model is instructed to only use the information provided by the app.

## Local setup

First, install the required packages:

```bash
pip install -r requirements.txt
```

Then run the app:

```bash
streamlit run app.py
```

## API key setup

The AI summary feature requires an OpenAI API key.

For local use, create this file:

```text
.streamlit/api_key.toml
```

Add your API key in this format:

```toml
OPENAI_API_KEY = "your_openai_api_key_here"
```

The real API key file is ignored through `.gitignore` and should not be uploaded to GitHub.

For Streamlit deployment, the API key should be added through Streamlit Cloud secrets instead of being stored in the GitHub repository.

## Required files

The project should include these files:

```text
app.py
README.md
requirements.txt
runtime.txt
.gitignore
.streamlit/api_key_example.toml
```

The project should not upload these files to GitHub:

```text
.venv
.streamlit/api_key.toml
```

## Example use cases

1. Compare a stock's historical performance against the S&P 500
2. Review basic risk and return metrics
3. Summarise recent company news in an equity research style format
4. Demonstrate finance, data analysis, and AI skills in a portfolio project
