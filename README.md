# RFM Customer Segmentation & Executive Revenue Analytics

An interactive customer analytics app combining RFM aggregation, standardized K-Means clustering, Pareto revenue concentration, and segment-level action recommendations.

**Live demo:** Add the deployed Streamlit URL here after deployment.

## Features
- Synthetic customer data on first launch; no API key required.
- Optional upload of transaction-level CSV data.
- RFM aggregation: recency, frequency, and monetary value.
- Log transforms, feature standardization, and configurable K-Means.
- Segment scorecard, revenue concentration curve, and customer explorer.
- Downloadable customer-level segment output.

## Upload schema
CSV must contain these columns:

| Column | Meaning |
|---|---|
| `customer_id` | Customer identifier |
| `order_id` | Unique order identifier |
| `order_date` | Date of order (parseable by pandas) |
| `amount` | Non-negative order amount |

Frequency is the count of distinct order IDs; monetary value is the sum of order amounts; recency is days since the latest order.

## Run locally
Python 3.11 is recommended.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
streamlit run app.py
```

## Methodology and limitations
RFM values are log-transformed and standardized before K-Means. Cluster IDs are arbitrary; human-readable segment labels are heuristic interpretations of cluster averages. Pareto share is measured from the highest-spending 20% of customers and is not forced to equal 80%. Synthetic-data outputs are illustrative only.

## Deploy
Deploy `app.py` from this repository using [Streamlit Community Cloud](https://share.streamlit.io/). Choose branch `main`. No secrets are required.
