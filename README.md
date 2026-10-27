# Finclude: Personalized RAG-Based Stock Investment Advisory Agent

A prototype of a retrieval-augmented LLM pipeline that answers a retail investor's question by retrieving recent market data from a vector database and passing it through a sequence of four LLM agents (market research, recommendation, historical analysis, forecast). Each agent's prompt also includes the user's own trading history, so the output is conditioned on what the user has been buying and selling.

This was a team project completed in July 2025. The code in this repository is a research prototype, not a production service.

## Problem

Retail investors collect information from scattered sources (portals, video platforms, social media), and broker research reports are written for professionals. The team's report frames this as information overload and fragmentation, which pushes individual investors toward unreliable sources and emotional decisions. The goal was to combine several structured and unstructured data sources in one retrieval layer and have an LLM produce a sourced, personalized summary instead of a generic one. Grounding the answer in retrieved documents was meant to reduce hallucination and keep the information current.

## Architecture

```
Data sources                Ingestion / embedding           Vector DB          Retrieval + agents
-----------------           ----------------------          ---------          ------------------
NewsAPI (news)       \                                                         user query
Reddit r/investing    \     get_data.py -> data/*.csv                              |
Yahoo Finance         ----> rag_db_setup.py               -> Qdrant         -> top-5 per collection
  (financials, prices)/     (whitespace cleanup,             6 collections      |
FRED (macro)         /       OpenAI text-embedding-3-small,  1536-d, cosine     v
Google Trends       /        LangChain Qdrant wrapper)                      4 sequential agents
                                                                            (gpt-4o-mini, T=0.2)
                                                            UserInfo.csv ---> injected into every prompt
```

**1. Data collection (`get_data.py`).** Collects data for 21 US tickers in three sectors: AI (NVDA, MSFT, AAPL, GOOGL, IBM, AMD, INTC), renewable energy (TSLA, ENPH, FSLR, BE, RUN, SPWR, PLUG) and pharma/biotech (JNJ, PFE, MRK, BNTX, GILD, REGN, AMGN). Sources and libraries:

| Dataset | Source / library | Output file |
|---|---|---|
| News articles (title + description) | NewsAPI (`newsapi-python`) | `data/news_articles.csv` |
| Social media posts and top 3 comments | Reddit r/investing (`praw`) | `data/social_media.csv` |
| Annual financial statements, flattened to text | Yahoo Finance (`yfinance`) | `data/financial_reports.csv` |
| CPI, unemployment rate, Fed funds rate (last 3 years) | FRED (`fredapi`) | `data/macro_indicators.csv` |
| Search interest per ticker (about 800 days) | Google Trends (`pytrends`) | `data/sentiment_data.csv` |
| Daily close and volume (2 years) | Yahoo Finance (`yfinance`) | `data/price_time_series.csv` |

**2. Embedding and storage (`rag_db_setup.py`).** Recreates six Qdrant collections (one per dataset; 1536 dimensions, cosine distance), converts each CSV row into a short text string, normalizes whitespace, embeds it with OpenAI `text-embedding-3-small` through LangChain's `OpenAIEmbeddings`, and uploads it with the original row id as metadata. Qdrant was run locally in Docker.

**3. Retrieval and agents (`agents_pipeline.py`).** Uses LangChain (`LLMChain`, `PromptTemplate`) with `gpt-4o-mini` at temperature 0.2:

1. **Market research agent.** Retrieves the top 5 documents from each of the six collections for the user query and summarizes market insights with their source ids. It is instructed not to make recommendations.
2. **Recommendation agent.** Produces a list of stocks expected to rise or fall, with short reasons, from the market summary.
3. **Historical analysis agent.** Extracts ticker-like tokens from the recommendations (a regex over 2 to 5 capital letters), retrieves their price/volume records from the price collection, and asks the model to relate the past month of prices to the market summary.
4. **Forecast agent.** Predicts performance and ranks the recommended stocks for the next three months.

Personalization comes from `UserInfo.csv`, a user trading history with the columns `Ticker, Date, Quantity, RemainingBalance` (positive quantity is a buy, negative is a sell). The schema was defined by the team. The file is rendered as a Markdown table and prepended to every agent prompt.

The report notes that the team first tried to use HyperCLOVA, as the competition recommended, but could not register for Naver Cloud Platform because all team members were minors at the time. They used gpt-4o-mini instead.

## Repository structure

```
finclude_보고서.pdf             Project report (Korean): motivation, data, architecture, results, future work
finclude_프로토타입.txt          Link to the web front-end prototype (Korean filename: "prototype")
finclude_소스코드/               Source code ("source code")
  get_data.py                  Collects the six datasets into data/*.csv
  rag_db_setup.py              Builds the Qdrant collections and uploads embeddings
  agents_pipeline.py           Four-step retrieval + LLM agent pipeline (CLI)
  .env.example                 Environment variables required by the scripts
```

The front-end prototype (main analysis tab, portfolio, market overview, settings) is described in the report and was hosted at https://finclude.qprism.space during the project. Its source code is not in this repository, and according to the report the front end had not yet been connected to the Python back end.

## How to run

The scripts read `.env`, `data/` and `UserInfo.csv` from the current working directory, so run them from `finclude_소스코드/`. No dependency versions were pinned in the original project; the code uses the older LangChain APIs (`langchain_community` chat model and embeddings, `LLMChain`), so a mid-2025 LangChain release is the most likely to work without changes.

```bash
cd finclude_소스코드

# 1. Dependencies
pip install pandas yfinance newsapi-python pytrends tweepy fredapi praw python-dotenv \
            langchain langchain-community openai qdrant-client tabulate

# 2. Credentials: copy the template and fill in your own keys
cp .env.example .env

# 3. Local Qdrant
docker run -p 6333:6333 qdrant/qdrant

# 4. Collect data (creates CSV files under data/)
mkdir -p data
python get_data.py

# 5. Embed and upload to Qdrant (drops and recreates the six collections)
python rag_db_setup.py

# 6. Provide a trading history file, e.g.
#    Ticker,Date,Quantity,RemainingBalance
#    NVDA,2025-06-10,50,11000
#    TSLA,2025-06-20,-10,7900
#    and save it as UserInfo.csv, then run:
python agents_pipeline.py --query "Recommend what stocks to buy about AI technology."
```

Notes:
- `UserInfo.csv` and the collected `data/` files are not included in the repository.
- `get_data.py` reads a Twitter/X bearer token and imports `tweepy`, but the current code collects social media data from Reddit only.
- Running the pipeline requires paid API access (OpenAI) and free API keys for NewsAPI, FRED and Reddit. Data collected today will differ from the July 2025 data used in the report.

## What the report concluded

The report shows one end-to-end run with the query "Recommend what stocks to buy about AI technology." on data collected up to 30 July 2025 (the report lists 1,560 news articles and 797 social media posts collected). The pipeline ranked NVDA, MSFT, GOOGL and AMD as expected to rise and flagged AAPL as expected to fall. The report compares this with price changes on 31 July 2025 (NVDA +2.14%, MSFT +0.13%, GOOGL +0.40%, AMD +1.17%, AAPL -1.05%), where the directions matched, and says repeated runs of the same query gave similar results.

The report itself states that a single query is not enough to judge accuracy, and presents the run as a demonstration of feasibility rather than an evaluation. No systematic benchmark or backtest was performed.

Future work listed in the report: expanding the dataset to more sectors, stabilizing outputs with prompt engineering (chain-of-thought, few-shot) and fine-tuning, translating final outputs into Korean, adding a final trade-suggestion agent that accounts for the user's holdings and cash, connecting the back end to the web front end, working with Mirae Asset Securities on real customer data for personalization, and using HyperCLOVA with LangChain for a more Korean-friendly service.

## Context

Finclude was a three-person student team project (team members listed in the report: Kim Hwan, Kim Jihyeok, Won Daehan) carried out within Include, a KAIST AI club, and finished in July 2025. The report was written in Korean for a competition that recommended HyperCLOVA and framed personalization around Mirae Asset brokerage customer data, with teams allowed to define their own customer-data schema. The report does not break down individual contributions.

## Limitations

- Evaluation is a single qualitative example compared against one day of price movement. There is no backtest, held-out evaluation or baseline comparison, so no claim about predictive accuracy can be made from this work.
- Numeric data (prices, macro indicators, trend scores) is turned into one sentence per row and retrieved by semantic similarity. Similarity search is not a reliable way to fetch a specific ticker's recent time series; the historical-analysis step can receive rows from the wrong dates or tickers.
- Ticker extraction is a regex over capital-letter words, so it can pick up non-ticker words such as "AI" or "ETF".
- The user's trading history is personalization by prompt injection only; it does not change retrieval.
- The data is a snapshot of 21 tickers. Some sources (social media, Google Trends) are rate-limited and noisy.
- Dependencies are unpinned and the LangChain APIs used are deprecated in newer releases.
- Output from this prototype is not investment advice.
