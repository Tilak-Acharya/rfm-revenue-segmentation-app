from __future__ import annotations
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(page_title="RFM Revenue Segmentation",page_icon="🛍️",layout="wide")

@st.cache_data
def generate_transactions(n=2200,seed=42):
    rng=np.random.default_rng(seed); profile=rng.choice(4,size=n,p=[.18,.32,.30,.20])
    rec=np.clip(rng.normal(np.array([24,75,180,310])[profile],22),1,365).astype(int)
    freq=np.maximum(1,rng.poisson(np.array([13,8,4,2])[profile])+1)
    money=np.round(freq*rng.lognormal(np.log(np.array([115,85,65,50])[profile]),.45),2)
    dates=pd.Timestamp.today().normalize()-pd.to_timedelta(rec,unit="D")
    return pd.DataFrame({"customer_id":[f"C{100000+i}" for i in range(n)],"last_purchase_date":dates,"frequency":freq,"monetary":money})

def aggregate(tx,as_of):
    required={"customer_id","order_date","order_id","amount"}; missing=required-set(tx.columns)
    if missing: raise ValueError("CSV missing columns: "+", ".join(sorted(missing)))
    tx=tx.copy(); tx["order_date"]=pd.to_datetime(tx["order_date"],errors="coerce"); tx["amount"]=pd.to_numeric(tx["amount"],errors="coerce")
    tx=tx.dropna(subset=["customer_id","order_date","order_id","amount"]); tx=tx[tx.amount>=0]
    if tx.empty: raise ValueError("No valid transaction rows found.")
    out=tx.groupby("customer_id").agg(last_purchase_date=("order_date","max"),frequency=("order_id","nunique"),monetary=("amount","sum")).reset_index()
    out["recency_days"]=(as_of-out["last_purchase_date"]).dt.days.clip(lower=0); return out

def kmeans(x,k,seed=42):
    rng=np.random.default_rng(seed); centers=x[rng.choice(len(x),k,replace=False)].copy()
    for _ in range(60):
        labels=((x[:,None,:]-centers[None,:,:])**2).sum(axis=2).argmin(axis=1)
        new=centers.copy()
        for j in range(k):
            if np.any(labels==j): new[j]=x[labels==j].mean(axis=0)
            else: new[j]=x[rng.integers(len(x))]
        if np.allclose(new,centers): break
        centers=new
    return ((x[:,None,:]-centers[None,:,:])**2).sum(axis=2).argmin(axis=1)

st.title("RFM Customer Segmentation & Executive Revenue Analytics")
st.caption("Recency · Frequency · Monetary value · K-Means clustering · Pareto revenue concentration")
st.info("Portfolio demonstration. Default data is synthetic; upload transaction-level CSV data to analyze real data.")
with st.sidebar:
    st.header("Analysis controls"); k=st.slider("Number of clusters",3,6,4)
    uploaded=st.file_uploader("Optional transaction CSV",type=["csv"])
    st.caption("Required columns: customer_id, order_id, order_date, amount")
try:
    if uploaded is not None: rfm=aggregate(pd.read_csv(uploaded),pd.Timestamp.today().normalize()); source="Uploaded transaction data"
    else:
        rfm=generate_transactions(); rfm["recency_days"]=(pd.Timestamp.today().normalize()-rfm.last_purchase_date).dt.days.clip(lower=0); source="Synthetic demo data"
except Exception as exc: st.error(str(exc)); st.stop()
if len(rfm)<=k: st.error(f"At least {k+1} customers are needed for {k} clusters."); st.stop()
raw=np.column_stack([np.log1p(rfm.recency_days),np.log1p(rfm.frequency),np.log1p(rfm.monetary)])
mu=raw.mean(axis=0); sd=raw.std(axis=0); sd[sd==0]=1; z=(raw-mu)/sd
rfm["cluster"]=kmeans(z,k)
summary=rfm.groupby("cluster",as_index=False).agg(customers=("customer_id","count"),avg_recency_days=("recency_days","mean"),avg_frequency=("frequency","mean"),avg_monetary=("monetary","mean"),total_revenue=("monetary","sum"))
summary["revenue_share_pct"]=summary.total_revenue/summary.total_revenue.sum()*100
summary["customer_share_pct"]=summary.customers/summary.customers.sum()*100
rc,fc,mc=rfm.recency_days.median(),rfm.frequency.median(),rfm.monetary.median()
labels={}
for row in summary.itertuples():
    if row.avg_recency_days<=rc and row.avg_frequency>=fc and row.avg_monetary>=mc: name="Champions"
    elif row.avg_recency_days<=rc and row.avg_frequency>=fc: name="Loyal customers"
    elif row.avg_recency_days>rc and row.avg_frequency>=fc: name="At risk"
    elif row.avg_recency_days>rc and row.avg_frequency<fc: name="Hibernating"
    else: name="Potential growth"
    labels[row.cluster]=name
summary["segment"]=summary.cluster.map(labels); rfm["segment"]=rfm.cluster.map(labels)
ranked=rfm.sort_values("monetary",ascending=False).reset_index(drop=True)
ranked["cumulative_revenue_pct"]=ranked.monetary.cumsum()/ranked.monetary.sum()*100
ranked["customer_pct"]=(np.arange(1,len(ranked)+1)/len(ranked))*100
top=ranked.head(max(1,int(np.ceil(len(ranked)*.2)))).monetary.sum()/ranked.monetary.sum()*100
st.caption(f"Data source: {source} · {len(rfm):,} customers")
a,b,c,d=st.columns(4); a.metric("Total revenue",f"${rfm.monetary.sum():,.0f}"); b.metric("Customers",f"{len(rfm):,}"); c.metric("Top 20% revenue share",f"{top:.1f}%"); d.metric("Median recency",f"{rfm.recency_days.median():.0f} days")
t1,t2,t3,t4=st.tabs(["Executive overview","Customer segments","RFM explorer","Data & methodology"])
with t1:
    left,right=st.columns(2)
    with left: st.subheader("Cumulative revenue concentration"); st.line_chart(ranked.iloc[::max(1,len(ranked)//250)].set_index("customer_pct")["cumulative_revenue_pct"])
    with right: st.subheader("Revenue by segment"); st.bar_chart(summary.set_index("segment")["total_revenue"])
    st.subheader("Executive segment scorecard")
    st.dataframe(summary[["segment","customers","customer_share_pct","avg_recency_days","avg_frequency","avg_monetary","total_revenue","revenue_share_pct"]].round(2),use_container_width=True,hide_index=True)
with t2:
    actions={"Champions":"VIP benefits, referrals, early access, and premium cross-sell.","Loyal customers":"Bundles, replenishment reminders, and loyalty milestones.","At risk":"Win-back outreach, personalized incentives, and service recovery.","Hibernating":"Low-cost reactivation; avoid expensive offers if engagement stays low.","Potential growth":"Onboarding, education, recommendations, and second-purchase incentives."}
    view=summary.copy(); view["recommended_action"]=view.segment.map(actions)
    st.dataframe(view[["segment","customers","revenue_share_pct","avg_recency_days","avg_frequency","avg_monetary","recommended_action"]].round(2),use_container_width=True,hide_index=True)
    chosen=st.selectbox("Inspect a segment",sorted(summary.segment.unique())); subset=rfm[rfm.segment==chosen]
    x,y=st.columns(2); x.metric("Customers in segment",f"{len(subset):,}"); y.metric("Segment revenue",f"${subset.monetary.sum():,.0f}")
    st.write("**Action playbook:** "+actions[chosen])
with t3:
    st.subheader("Recency vs. monetary value by segment")
    st.scatter_chart(rfm,x="recency_days",y="monetary",color="segment",size="frequency")
    st.dataframe(rfm.head(100),use_container_width=True,hide_index=True)
with t4:
    st.markdown("""**RFM definitions**
- Recency: days since the latest purchase (lower is better).
- Frequency: distinct orders in the available history.
- Monetary: sum of transaction amounts.
 
**Method**
1. Aggregate transactions to customer-level RFM.
2. Apply log1p and standardize each RFM dimension.
3. Run a NumPy K-Means implementation with configurable cluster count.
4. Summarize customer and revenue metrics; assign heuristic segment labels.
5. Rank customers by revenue and calculate cumulative revenue concentration.

Cluster IDs are arbitrary; segment labels are heuristic, not ground truth. Synthetic data is illustrative only.""")
    st.download_button("Download customer-level RFM output",rfm.to_csv(index=False).encode(),"rfm_customer_segments.csv","text/csv")
