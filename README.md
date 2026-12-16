# Stock Volatility Dashboard

How does volatility differ across AAPL, AMZN, GOOGL, META and MSFT (2018–2024)?

[Live dashboard](https://stockvolatilitypipeline-httaxrurythaxwryycg2pz.streamlit.app/)

## Method
- Daily prices from Yahoo Finance, converted to log returns
- GARCH(1,1) for conditional volatility
- Historical 95% Value at Risk
- Spectral analysis to look for cycles

## Findings
- META had the largest 95% daily VaR (about 3.9%).
- AAPL had the most persistent volatility (alpha + beta ≈ 0.96).

## Run
pip install -r requirements.txt
python pipeline.py
streamlit run app.py
