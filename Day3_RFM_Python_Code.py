"""
DAY 3: CITIZEN SEGMENTATION USING RFM ANALYSIS
=================================================
Input : data/Citizen_Service_CLEANED.xlsx
Output: outputs/Day3_RFM_Segmented_Citizens.xlsx, charts/11-15*.png
"""
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans

sns.set_style("whitegrid")
plt.rcParams["figure.dpi"] = 130
CHART_DIR = "charts"

df = pd.read_excel("data/Citizen_Service_CLEANED.xlsx", parse_dates=["Created_Date", "Closed_Date"])

SNAPSHOT_DATE = df["Created_Date"].max() + pd.Timedelta(days=1)

# Priority weight used to compute "Value" (Monetary equivalent) of each request
PRIORITY_WEIGHT = {"Low": 1, "Medium": 2, "High": 3, "Critical": 5}
df["Request_Value"] = df["Priority"].map(PRIORITY_WEIGHT)
# add a small efficiency-linked bonus reflecting service importance/impact
df["Request_Value"] = df["Request_Value"] + (df["Service_Efficiency_Score"].fillna(50) / 100)

rfm = df.groupby("Citizen_ID").agg(
    Recency=("Created_Date", lambda x: (SNAPSHOT_DATE - x.max()).days),
    Frequency=("Request_ID", "count"),
    Monetary=("Request_Value", "sum"),
).reset_index()

print("RFM table (first rows):\n", rfm.head())
print("\nRFM summary stats:\n", rfm[["Recency", "Frequency", "Monetary"]].describe())

# ---- RFM Scoring (1-5, 5 = best) ----
rfm["R_Score"] = pd.qcut(rfm["Recency"], 5, labels=[5, 4, 3, 2, 1]).astype(int)
rfm["F_Score"] = pd.qcut(rfm["Frequency"].rank(method="first"), 5, labels=[1, 2, 3, 4, 5]).astype(int)
rfm["M_Score"] = pd.qcut(rfm["Monetary"], 5, labels=[1, 2, 3, 4, 5]).astype(int)
rfm["RFM_Score"] = rfm["R_Score"].astype(str) + rfm["F_Score"].astype(str) + rfm["M_Score"].astype(str)
rfm["RFM_Total"] = rfm["R_Score"] + rfm["F_Score"] + rfm["M_Score"]

def segment_citizen(row):
    r, f, m = row["R_Score"], row["F_Score"], row["M_Score"]
    if r >= 4 and f >= 4:
        return "Highly Active Citizens"
    elif r >= 3 and f >= 3:
        return "Regular Service Users"
    elif r <= 2 and f <= 2 and m <= 2:
        return "At-Risk Citizens"
    elif f == 1 and r >= 4:
        return "New Users"
    else:
        return "Low Engagement Citizens"

rfm["Segment"] = rfm.apply(segment_citizen, axis=1)
print("\nSegment counts:\n", rfm["Segment"].value_counts())

# ---- K-Means clustering (on standardized R, F, M) ----
X = rfm[["Recency", "Frequency", "Monetary"]].copy()
X_scaled = StandardScaler().fit_transform(X)

inertia = []
K_range = range(2, 8)
for k in K_range:
    km = KMeans(n_clusters=k, random_state=42, n_init=10).fit(X_scaled)
    inertia.append(km.inertia_)

plt.figure(figsize=(7, 5))
plt.plot(list(K_range), inertia, marker="o")
plt.title("Elbow Method for Optimal K")
plt.xlabel("Number of Clusters (K)"); plt.ylabel("Inertia")
plt.tight_layout(); plt.savefig(f"{CHART_DIR}/11_elbow_method.png"); plt.close()

OPTIMAL_K = 4
kmeans = KMeans(n_clusters=OPTIMAL_K, random_state=42, n_init=10)
rfm["Cluster"] = kmeans.fit_predict(X_scaled)

cluster_profile = rfm.groupby("Cluster")[["Recency", "Frequency", "Monetary"]].mean().round(2)
cluster_profile["Citizen_Count"] = rfm["Cluster"].value_counts().sort_index()
print("\nK-Means Cluster Profile:\n", cluster_profile)

# ---- Visualizations ----
plt.figure(figsize=(15, 4))
for i, col in enumerate(["Recency", "Frequency", "Monetary"], 1):
    plt.subplot(1, 3, i)
    sns.histplot(rfm[col], bins=25, color="#3F51B5", kde=True)
    plt.title(f"{col} Distribution")
plt.tight_layout(); plt.savefig(f"{CHART_DIR}/12_rfm_distributions.png"); plt.close()

plt.figure(figsize=(9, 5))
seg_order = rfm["Segment"].value_counts().index
sns.countplot(data=rfm, y="Segment", order=seg_order, palette="Spectral")
plt.title("Citizen Segment Comparison (RFM Rule-Based)")
plt.xlabel("Number of Citizens"); plt.ylabel("")
plt.tight_layout(); plt.savefig(f"{CHART_DIR}/13_segment_comparison.png"); plt.close()

fig = plt.figure(figsize=(8, 7))
ax = fig.add_subplot(111, projection="3d")
scatter = ax.scatter(rfm["Recency"], rfm["Frequency"], rfm["Monetary"], c=rfm["Cluster"], cmap="tab10", s=25)
ax.set_xlabel("Recency (days)"); ax.set_ylabel("Frequency"); ax.set_zlabel("Monetary (Value)")
ax.set_title("K-Means Clusters (3D RFM Space)")
plt.tight_layout(); plt.savefig(f"{CHART_DIR}/14_kmeans_3d_clusters.png"); plt.close()

plt.figure(figsize=(8, 6))
sns.scatterplot(data=rfm, x="Frequency", y="Monetary", hue="Segment", palette="Set1", s=50, alpha=0.75)
plt.title("Frequency vs Monetary Value by Segment")
plt.tight_layout(); plt.savefig(f"{CHART_DIR}/15_freq_vs_monetary_segment.png"); plt.close()

rfm_out = rfm.merge(
    df.groupby("Citizen_ID")["Borough"].agg(lambda x: x.mode().iloc[0]).reset_index(),
    on="Citizen_ID", how="left"
)
rfm_out.to_excel("outputs/Day3_RFM_Segmented_Citizens.xlsx", index=False)
cluster_profile.to_csv("outputs/Day3_Cluster_Profile.csv")

print("\nDay 3 RFM outputs saved.")
