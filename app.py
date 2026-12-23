from __future__ import annotations
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

st.set_page_config(page_title="RFM Revenue Segmentation", page_icon="🛍️", layout="wide")

@st.cache_data
def generate_transactions(n_customers=2200, seed=42):
    rng=np.random.default_rng(seed)
    profile=rng.choice(4,size=n_customers,p=[.18,.32,.30,.20])
    recency=np.clip(rng.normal(np.array([24,75,180,310])[profile],22),1,365).astype(int)
    frequency=np.maximum(1,rng.poisson(np.array([13,8,4,2])[profile])+1)
    monetary=np.round(frequency*rng.lognormal(np.log(np.array([115,85,65,50])[profile]),.45),2)
    dates=pd.Timestamp.today().normalize()-pd.to_timedelta(recency,unit="D")
    return pd.DataFrame({"customer_id":[f"C{100000+i}" for i in range(n_customers)],"last_purchase_date":dates,"frequency":frequency,"monetary":monetary})

def aggregate_transactions(tx,as_of):
    required={"customer_id","order_date","order_id","amount"}
    missing=required-set(tx.columns)
    if missing: raise ValueError("Transaction CSV is missing columns: "+", ".join(sorted(missing)))
    work=tx.copy()
    work["order_date"]=pd.to_datetime(work["order_date"],errors="coerce")
    work["amount"]=pd.to_numeric(work["amount"],errors="coerce")
    work=work.dropna(subset=["customer_id","order_date","order_id","amount"])
    work=work[work["amount"]>=0]
    if work.empty: raise ValueError("No valid transaction rows found.")
    out=work.groupby("customer_id").agg(last_purchase_date=("order_date","max"),frequency=("order_id","nunique"),monetary=("amount","sum")).reset_index()
    out["recency_days"]=(as_of-out["last_purchase_date"]).dt.days.clip(lower=0)
    return out

def label_segments(summary):
    result={}
    rc,fc,mc=summary["recency_days"].median(),summary["frequency"].median(),summary["monetary"].median()
    for row in summary.itertuples():
        if row.recency_days<=rc and row.frequency>=fc and row.monetary>=mc: name="Champions"
        elif row.recency_days<=rc and row.frequency>=fc: name="Loyal customers"
        elif row.recency_days>rc and row.frequency>=fc: name="At risk"
        elif row.recency_days>rc and row.frequency<fc: name="Hibernating"
        else: name="Potential growth"
        result[int(row.cluster)]=name
    return result

st.title("RFM Customer Segmentation & Executive Revenue Analytics")
st.caption("Recency · Frequency · Monetary value · K-Means · Pareto revenue concentration")
st.info("Portfolio demonstration. Default data is synthetic; upload transaction-level CSV data to analyze real data.")
with st.sidebar:
    st.header("Analysis controls")
    k=st.slider("Number of clusters",3,6,4)
    uploaded=st.file_uploader("Optional transaction CSV",type=["csv"])
    st.caption("Required columns: customer_id, order_id, order_date, amount")
try:
    if uploaded is not None:
        rfm=aggregate_transactions(pd.read_csv(uploaded),pd.Timestamp.today().normalize())
        source_label="Uploaded transaction data"
    else:
        rfm=generate_transactions()
        rfm["recency_days"]=(pd.Timestamp.today().normalize()-rfm["last_purchase_date"]).dt.days.clip(lower=0)
        source_label="Synthetic demo data"
except Exception as exc:
    st.error(str(exc)); st.stop()
if len(rfm)<=k:
    st.error(f"At least {k+1} customers are needed for {k} clusters."); st.stop()
features=np.column_stack([np.log1p(rfm["recency_days"]),np.log1p(rfm["frequency"]),np.log1p(rfm["monetary"])])
scaled=StandardScaler().fit_transform(features)
rfm["cluster"]=KMeans(n_clusters=k,n_init=20,random_state=42).fit_predict(scaled)
summary=rfm.groupby("cluster",as_index=False).agg(customers=("customer_id","count"),avg_recency_days=("recency_days","mean"),avg_frequency=("frequency","mean"),avg_monetary=("monetary","mean"),total_revenue=("monetary","sum"))
summary["revenue_share_pct"]=summary["total_revenue"]/summary["total_revenue"].sum()*100
summary["customer_share_pct"]=summary["customers"]/summary["customers"].sum()*100
labels=label_segments(summary); summary["segment"]=summary["cluster"].map(labels)
sorted_customers=rfm.sort_values("monetary",ascending=False).reset_index(drop=True)
sorted_customers["cumulative_revenue_pct"]=sorted_customers["monetary"].cumsum()/sorted_customers["monetary"].sum()*100
sorted_customers["customer_pct"]=(np.arange(1,len(sorted_customers)+1)/len(sorted_customers))*100
top20_count=max(1,int(np.ceil(len(sorted_customers)*.20)))
top20_share=sorted_customers.head(top20_count)["monetary"].sum()/sorted_customers["monetary"].sum()*100
revenue=float(rfm["monetary"].sum())
st.caption(f"Data source: {source_label} · {len(rfm):,} customers")
a,b,c,d=st.columns(4)
a.metric("Total revenue",f"${revenue:,.0f}"); b.metric("Customers",f"{len(rfm):,}")
c.metric("Top 20% revenue share",f"{top20_share:.1f}%"); d.metric("Median recency",f"{rfm['recency_days'].median():.0f} days")
tab1,tab2,tab3,tab4=st.tabs(["Executive overview","Customer segments","RFM explorer","Data & methodology"])
with tab1:
    left,right=st.columns(2)
    with left:
        pareto=sorted_customers.iloc[::max(1,len(sorted_customers)//250)].copy()
        if pareto.index[-1]!=len(sorted_customers)-1: pareto=pd.concat([pareto,sorted_customers.tail(1)])
        fig=px.line(pareto,x="customer_pct",y="cumulative_revenue_pct",title="Cumulative revenue concentration (Pareto curve)",labels={"customer_pct":"Cumulative customers (%)","cumulative_revenue_pct":"Cumulative revenue (%)"})
        fig.add_hline(y=80,line_dash="dash",annotation_text="80% revenue"); st.plotly_chart(fig,use_container_width=True)
    with right:
        fig=px.bar(summary.sort_values("total_revenue",ascending=False),x="segment",y="total_revenue",color="segment",title="Revenue by customer segment")
        st.plotly_chart(fig,use_container_width=True)
    st.subheader("Executive segment scorecard")
    st.dataframe(summary[["segment","customers","customer_share_pct","avg_recency_days","avg_frequency","avg_monetary","total_revenue","revenue_share_pct"]].round(2),use_container_width=True,hide_index=True)
with tab2:
    playbook={"Champions":"Protect experience; VIP benefits, referrals, early access, and premium cross-sell.","Loyal customers":"Grow wallet share with bundles, replenishment reminders, and loyalty milestones.","At risk":"Run win-back outreach; test personalized incentives and service recovery.","Hibernating":"Use low-cost reactivation journeys; suppress expensive offers if engagement stays low.","Potential growth":"Nurture with onboarding, education, recommendations, and second-purchase incentives."}
    view=summary.copy(); view["recommended_action"]=view["segment"].map(playbook)
    st.dataframe(view[["segment","customers","revenue_share_pct","avg_recency_days","avg_frequency","avg_monetary","recommended_action"]].round(2),use_container_width=True,hide_index=True)
    chosen=st.selectbox("Inspect a segment",sorted(summary["segment"].unique()))
    cluster_id=int(summary.loc[summary["segment"]==chosen,"cluster"].iloc[0]); subset=rfm[rfm["cluster"]==cluster_id]
    x,y=st.columns(2); x.metric("Customers in segment",f"{len(subset):,}"); y.metric("Segment revenue",f"${subset['monetary'].sum():,.0f}")
    st.write("**Action playbook:** "+playbook[chosen])
with tab3:
    sample=rfm.sample(min(1200,len(rfm)),random_state=42).copy(); sample["segment"]=sample["cluster"].map(labels)
    fig=px.scatter(sample,x="recency_days",y="monetary",size="frequency",color="segment",hover_data=["customer_id"],title="Recency vs. monetary value by segment")
    st.plotly_chart(fig,use_container_width=True)
    st.dataframe(rfm.assign(segment=rfm["cluster"].map(labels)).head(100),use_container_width=True,hide_index=True)
with tab4:
    st.markdown("""
**RFM definitions**
- Recency: days since the customer's latest purchase (lower is better).
- Frequency: distinct orders in the available transaction history (higher is better).
- Monetary: sum of transaction amounts in the available history (higher is better).

**Method**
1. Aggregate transaction-level rows to customer-level RFM.
2. Apply log1p to reduce skew and standardize the three dimensions.
3. Fit K-Means with a configurable number of clusters.
4. Summarize cluster size and revenue; label clusters from relative behavior.
5. Rank customers by revenue and calculate cumulative revenue concentration.

Cluster IDs are arbitrary. Segment labels are heuristic interpretations of cluster averages. The top-20% revenue share is calculated from the highest-spending 20% of customers, not assumed to be exactly 80%.
""")
    st.download_button("Download customer-level RFM output",rfm.assign(segment=rfm["cluster"].map(labels)).to_csv(index=False).encode("utf-8"),"rfm_customer_segments.csv","text/csv")
