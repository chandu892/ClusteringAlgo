from sklearn.datasets import load_iris
from sklearn.cluster import KMeans, DBSCAN
from sklearn.mixture import GaussianMixture
import joblib
import os

os.makedirs("models", exist_ok=True)

iris = load_iris()
X = iris.data

# KMeans
kmeans = KMeans(
    n_clusters=3,
    random_state=42
)
kmeans.fit(X)
joblib.dump(kmeans, "models/kmeans.pkl")

# DBSCAN
dbscan = DBSCAN(
    eps=0.5,
    min_samples=5
)
dbscan.fit(X)
joblib.dump(dbscan, "models/dbscan.pkl")

# GMM
gmm = GaussianMixture(
    n_components=3,
    random_state=42
)
gmm.fit(X)
joblib.dump(gmm, "models/gmm.pkl")

print("Models saved successfully.")