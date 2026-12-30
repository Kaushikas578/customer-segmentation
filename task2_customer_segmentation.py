# Task 02: Group retail store customers with K-means
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

df = pd.read_csv("Mall_Customers.csv")
cols = ["Annual Income (k$)", "Spending Score (1-100)"]
X = df[cols]  # both are on a similar scale, so no scaling is needed

# Choose the number of clusters
ks = range(2, 11)
inertia, sil = [], []
for k in ks:
    m = KMeans(n_clusters=k, n_init=10, random_state=42).fit(X)
    inertia.append(m.inertia_)
    sil.append(silhouette_score(X, m.labels_))
    print(f"k={k}  inertia={m.inertia_:,.0f}  silhouette={sil[-1]:.3f}")

plt.plot(ks, inertia, marker="o")
plt.xlabel("Number of clusters (k)")
plt.ylabel("Inertia")
plt.title("Elbow method")
plt.savefig("elbow.png", dpi=150)
plt.show()

model = KMeans(n_clusters=5, n_init=10, random_state=42).fit(X)
df["Cluster"] = model.labels_

summary = df.groupby("Cluster")[["Age"] + cols].mean().round(1)
summary["Customers"] = df["Cluster"].value_counts()
print(summary.to_string())

for c, group in df.groupby("Cluster"):
    plt.scatter(group[cols[0]], group[cols[1]], label=f"Cluster {c}")
plt.scatter(*model.cluster_centers_.T, c="black", marker="X", s=150, label="Centres")
plt.xlabel(cols[0])
plt.ylabel(cols[1])
plt.title("Customer segments")
plt.legend()
plt.savefig("clusters.png", dpi=150)
plt.show()

df.to_csv("clustered_customers.csv", index=False)
