import pandas as pd
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans

# LOAD DATASET

data = pd.read_csv("Mall_Customers.csv")

# SHOW DATA

print(data.head())

# SELECT FEATURES

X = data[['Annual Income (k$)', 'Spending Score (1-100)']]

# APPLY KMEANS

kmeans = KMeans(
    n_clusters=5,
    random_state=42
)

# CREATE CLUSTERS

data['Cluster'] = kmeans.fit_predict(X)

# VISUALIZATION

plt.figure(figsize=(8,6))

plt.scatter(
    X.iloc[:,0],
    X.iloc[:,1],
    c=data['Cluster']
)

# CENTROIDS

plt.scatter(
    kmeans.cluster_centers_[:,0],
    kmeans.cluster_centers_[:,1],
    s=200,
    marker='X'
)

plt.xlabel("Annual Income")

plt.ylabel("Spending Score")

plt.title("Customer Segmentation")

plt.show()