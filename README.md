# Historical Retail Revenue & RFM Intelligence — v2

A Streamlit app built on UCI's real historical Online Retail transactions (2010–2011), rather than generated demo records.

## Features
- Downloads the official UCI archive and caches it for 24 hours; accepts compatible CSV uploads.
- Cleans cancellation invoices, returns, missing IDs and invalid transaction values (configurable return handling).
- Builds monthly sales/order trends, customer-level RFM, K-Means segments, revenue concentration and an action playbook.
- Exports cleaned transactions and customer-level RFM outputs.

## Run
```bash
pip install -r requirements.txt
streamlit run app.py
```

## Data provenance
Chen, D. (2015). *Online Retail* [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5BW33
Dataset page: https://archive.ics.uci.edu/dataset/352/online+retail
License: CC BY 4.0 (attribution required). Source period: 1 Dec 2010–9 Dec 2011. Historical research data, not a live transaction feed.
