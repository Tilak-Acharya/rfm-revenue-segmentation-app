from __future__ import annotations

import io
import zipfile
import numpy as np
import pandas as pd
import plotly.express as px
import requests
import streamlit as st
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

st.set_page_config(page_title="Historical Retail Revenue & RFM Intelligence | v2", page_icon="🛍️", layout="wide")
UCI_ZIP = "https://archive.ics.uci.edu/static/public/352/online+retail.zip"

@st.cache_data(ttl=86400, show_spinner="Downloading UCI's historical retail transactions…")
def load_uci_data() -> pd.DataFrame:
    response = requests.get(UCI_ZIP, timeout=90)
    response.raise_for_status()
    with zipfile.ZipFile(io.BytesIO(response.content)) as archive:
        candidates = [n for n in archive.namelist() if n.lower().endswith((".xlsx", ".xls"))]
        if not candidates:
            raise ValueError("The UCI archive did not contain an Excel workbook.")
        with archive.open(candidates[0]) as file:
            return pd.read_excel(file)

def normalize_upload(raw: pd.DataFrame) -> pd.DataFrame:
    aliases = {"customer_id": "CustomerID", "order_id": "InvoiceNo", "order_date": "InvoiceDate",
               "amount": "Amount", "quantity": "Quantity", "unitprice": "UnitPrice", "country": "Country"}
    frame = raw.rename(columns={c: aliases.get(c.lower().strip(), c) for c in raw.columns}).copy()
    if "Amount" not in frame.columns and {"Quantity", "UnitPrice"}.issubset(frame.columns):
        frame["Amount"] = pd.to_numeric(frame["Quantity"], errors="coerce") * pd.to_numeric(frame["UnitPrice"], errors="coerce")
    required = {"CustomerID", "InvoiceNo", "InvoiceDate", "Amount"}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError("Required fields missing: " + ", ".join(sorted(missing)) + ". Use CustomerID, InvoiceNo, InvoiceDate and Amount, or UCI-style columns.")
    frame["InvoiceDate"] = pd.to_datetime(frame["InvoiceDate"], errors="coerce")
    frame["Amount"] = pd.to_numeric(frame["Amount"], errors="coerce")
    frame = frame.dropna(subset=["CustomerID", "InvoiceNo", "InvoiceDate", "Amount"])
    frame["CustomerID"] = frame["CustomerID"].astype(str).str.replace(r"\.0$", "", regex=True)
    return frame

def clean_transactions(raw: pd.DataFrame, include_returns: bool) -> pd.DataFrame:
    frame = normalize_upload(raw)
    if "Quantity" in frame.columns:
        frame["Quantity"] = pd.to_numeric(frame["Quantity"], errors="coerce")
    cancelled = frame["InvoiceNo"].astype(str).str.upper().str.startswith("C")
    if not include_returns:
        frame = frame.loc[~cancelled].copy()
        if "Quantity" in frame.columns:
            frame = frame.loc[frame["Quantity"] > 0]
        frame = frame.loc[frame["Amount"] > 0]
    return frame

def build_rfm(tx: pd.DataFrame, as_of: pd.Timestamp) -> pd.DataFrame:
    grouped = tx.groupby("CustomerID").agg(
        last_purchase_date=("InvoiceDate", "max"),
        frequency=("InvoiceNo", "nunique"),
        monetary=("Amount", "sum"),
        units=("Quantity", "sum") if "Quantity" in tx.columns else ("Amount", "count"),
    ).reset_index().rename(columns={"CustomerID": "customer_id"})
    grouped["recency_days"] = (as_of - grouped["last_purchase_date"]).dt.days.clip(lower=0)
    return grouped

def assign_segments(rfm: pd.DataFrame, k: int):
    features = np.column_stack([np.log1p(rfm["recency_days"]), np.log1p(rfm["frequency"]), np.log1p(rfm["monetary"].clip(lower=0))])
    scaled = StandardScaler().fit_transform(features)
    result = rfm.copy()
    result["cluster"] = KMeans(n_clusters=k, n_init=20, random_state=42).fit_predict(scaled)
    stats = result.groupby("cluster", as_index=False).agg(customers=("customer_id", "count"),
        avg_recency_days=("recency_days", "mean"), avg_frequency=("frequency", "mean"),
        avg_monetary=("monetary", "mean"), revenue=("monetary", "sum"))
    r_med, f_med, m_med = result["recency_days"].median(), result["frequency"].median(), result["monetary"].median()
    def label(row):
        if row.avg_recency_days <= r_med and row.avg_frequency >= f_med and row.avg_monetary >= m_med: return "Champions"
        if row.avg_recency_days <= r_med and row.avg_frequency >= f_med: return "Loyal customers"
        if row.avg_recency_days > r_med and row.avg_frequency >= f_med: return "At risk"
        if row.avg_recency_days > r_med and row.avg_frequency < f_med: return "Hibernating"
        return "Potential growth"
    stats["segment"] = stats.apply(label, axis=1)
    result = result.merge(stats[["cluster", "segment"]], on="cluster", how="left")
    stats["revenue_share_pct"] = stats["revenue"] / max(stats["revenue"].sum(), 1e-9) * 100
    stats["customer_share_pct"] = stats["customers"] / stats["customers"].sum() * 100
    return result, stats

st.title("Historical Retail Revenue & RFM Intelligence")
st.caption("Version 2 · UCI transaction history · Monthly trends · Customer cohorts · K-Means RFM segmentation · Pareto analysis")
st.info("The default source is a real historical UK online-retail transaction sample (2010–2011). It is public research data, not live commerce data.")
with st.sidebar:
    st.header("Data & analysis controls")
    uploaded = st.file_uploader("Optional transaction CSV", type=["csv"])
    include_returns = st.checkbox("Include returns / cancellations", value=False)
    k = st.slider("RFM clusters", 3, 6, 4)
try:
    raw = pd.read_csv(uploaded) if uploaded is not None else load_uci_data()
    tx = clean_transactions(raw, include_returns)
    if tx.empty:
        st.error("No valid transactions remain after cleaning.")
        st.stop()
except Exception as exc:
    st.error(f"Could not load or clean transactions: {exc}")
    st.markdown("Download the original workbook from [UCI Online Retail](https://archive.ics.uci.edu/dataset/352/online+retail) and upload a CSV version.")
    st.stop()

min_date, max_date = tx["InvoiceDate"].min().normalize(), tx["InvoiceDate"].max().normalize()
with st.sidebar:
    start_date, end_date = st.date_input("Transaction window", value=(min_date.date(), max_date.date()), min_value=min_date.date(), max_value=max_date.date())
filtered = tx[(tx["InvoiceDate"] >= pd.Timestamp(start_date)) & (tx["InvoiceDate"] < pd.Timestamp(end_date) + pd.Timedelta(days=1))].copy()
if filtered.empty:
    st.warning("No transactions in the selected date window.")
    st.stop()
as_of = pd.Timestamp(end_date) + pd.Timedelta(days=1)
rfm = build_rfm(filtered, as_of)
if len(rfm) <= k:
    st.error(f"Need at least {k+1} customers for {k} clusters.")
    st.stop()
rfm, segment_stats = assign_segments(rfm, k)
revenue = float(filtered["Amount"].sum())
orders = filtered["InvoiceNo"].nunique()
customers = filtered["CustomerID"].nunique()
monthly = filtered.assign(month=filtered["InvoiceDate"].dt.to_period("M").dt.to_timestamp()).groupby("month", as_index=False).agg(revenue=("Amount", "sum"), orders=("InvoiceNo", "nunique"))
monthly["avg_order_value"] = monthly["revenue"] / monthly["orders"].replace(0, np.nan)
repeat_share = (rfm["frequency"] > 1).mean()
ranked = rfm.sort_values("monetary", ascending=False).reset_index(drop=True)
ranked["cum_revenue_pct"] = ranked["monetary"].cumsum() / max(ranked["monetary"].sum(), 1e-9) * 100
ranked["customer_pct"] = (np.arange(1, len(ranked)+1) / len(ranked)) * 100
pareto20 = ranked.head(max(1, int(np.ceil(len(ranked)*.20))))["monetary"].sum() / max(revenue, 1e-9) * 100

m1,m2,m3,m4 = st.columns(4)
m1.metric("Net sales", f"£{revenue:,.0f}")
m2.metric("Orders", f"{orders:,}")
m3.metric("Identified customers", f"{customers:,}")
m4.metric("Repeat-customer share", f"{repeat_share:.1%}")
st.caption(f"Source: {'Uploaded CSV' if uploaded else 'UCI Online Retail'} · {filtered['InvoiceDate'].min():%d %b %Y} to {filtered['InvoiceDate'].max():%d %b %Y} · {len(filtered):,} transaction lines · values in GBP")

t1,t2,t3,t4 = st.tabs(["Historical performance", "Customer segments", "RFM explorer", "Data & methodology"])
with t1:
    left,right = st.columns(2)
    with left:
        st.plotly_chart(px.line(monthly, x="month", y="revenue", markers=True, title="Monthly net sales", labels={"month":"Month", "revenue":"Revenue (£)"}), use_container_width=True)
    with right:
        st.plotly_chart(px.bar(monthly, x="month", y="orders", title="Monthly order volume", labels={"month":"Month", "orders":"Orders"}), use_container_width=True)
    a,b = st.columns(2)
    with a:
        st.plotly_chart(px.bar(segment_stats.sort_values("revenue", ascending=False), x="segment", y="revenue", color="segment", title="Revenue by RFM segment", labels={"revenue":"Revenue (£)"}), use_container_width=True)
    with b:
        st.plotly_chart(px.line(ranked.iloc[::max(1,len(ranked)//250)], x="customer_pct", y="cum_revenue_pct", title="Customer revenue concentration (Pareto)", labels={"customer_pct":"Cumulative customers (%)", "cum_revenue_pct":"Cumulative revenue (%)"}), use_container_width=True)
    st.metric("Top 20% of customers' revenue share", f"{pareto20:.1f}%")
    st.dataframe(segment_stats[["segment","customers","customer_share_pct","avg_recency_days","avg_frequency","avg_monetary","revenue","revenue_share_pct"]].round(2), use_container_width=True, hide_index=True)
with t2:
    actions = {"Champions":"Protect loyalty; VIP service, referrals and early access.","Loyal customers":"Grow wallet share through bundles and replenishment journeys.","At risk":"Test win-back journeys and service recovery; measure incremental lift.","Hibernating":"Use low-cost reactivation; avoid expensive blanket discounts.","Potential growth":"Improve onboarding and encourage a second purchase."}
    view = segment_stats.copy()
    view["recommended_playbook"] = view["segment"].map(actions)
    st.dataframe(view[["segment","customers","customer_share_pct","revenue","revenue_share_pct","avg_recency_days","avg_frequency","recommended_playbook"]].round(2), use_container_width=True, hide_index=True)
    selected = st.selectbox("Inspect segment", sorted(rfm["segment"].unique()))
    subset = rfm[rfm["segment"] == selected]
    a,b,c = st.columns(3)
    a.metric("Customers", f"{len(subset):,}")
    b.metric("Segment revenue", f"£{subset['monetary'].sum():,.0f}")
    c.metric("Average recency", f"{subset['recency_days'].mean():.0f} days")
    st.write("**Suggested playbook:** " + actions.get(selected, "Review segment behavior before selecting an action."))
    st.dataframe(subset.sort_values("monetary", ascending=False).head(100), use_container_width=True, hide_index=True)
with t3:
    sample = rfm.sample(min(1800,len(rfm)), random_state=42)
    st.plotly_chart(px.scatter(sample, x="recency_days", y="monetary", size="frequency", color="segment", hover_data=["customer_id"], title="Recency vs. monetary value", labels={"recency_days":"Recency (days)","monetary":"Monetary (£)"}), use_container_width=True)
    st.dataframe(rfm.sort_values("monetary", ascending=False).head(200), use_container_width=True, hide_index=True)
    st.download_button("Download customer-level RFM output", rfm.to_csv(index=False).encode(), "historical_rfm_segments.csv", "text/csv")
with t4:
    st.markdown("""
    **Dataset provenance:** Chen, D. (2015). *Online Retail* [Dataset]. UCI Machine Learning Repository. DOI: [10.24432/C5BW33](https://doi.org/10.24432/C5BW33). The dataset contains 541,909 transaction lines from 1 Dec 2010 to 9 Dec 2011. Licensed CC BY 4.0; attribution is required.

    **Cleaning:** cancellation invoices (invoice number starts with C), non-positive quantities and non-positive transaction amounts are excluded by default. Missing customer IDs and invalid dates/amounts are dropped. Toggle returns/cancellations in the sidebar to include them in the transaction view; customer-level RFM then reflects their signed values.

    **RFM:** recency is days since last purchase relative to the selected window end; frequency is distinct invoices; monetary is sum of line amount in GBP. Log1p transform and standardization precede K-Means. Segment names are heuristic summaries, not the raw cluster IDs.

    **Historical analysis:** monthly revenue/order trends and customer revenue concentration are descriptive. This is not a live feed, and the source period is 2010–2011.
    """)
    st.download_button("Download cleaned transaction sample", filtered.to_csv(index=False).encode(), "uci_online_retail_cleaned.csv", "text/csv")
