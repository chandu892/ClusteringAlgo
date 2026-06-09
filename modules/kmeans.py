import streamlit as st
import matplotlib.pyplot as plt
import joblib
from sklearn.datasets import load_iris

def run():

    st.header("K-Means Clustering")

    iris = load_iris()

    X = iris.data

    model = joblib.load("models/kmeans.pkl")

    labels = model.predict(X)

    fig, ax = plt.subplots()

    ax.scatter(
        X[:,0],
        X[:,1],
        c=labels
    )

    ax.scatter(
        model.cluster_centers_[:,0],
        model.cluster_centers_[:,1],
        marker="X",
        s=200
    )

    ax.set_xlabel("Sepal Length")
    ax.set_ylabel("Sepal Width")
    ax.set_title("K-Means Clustering")

    st.pyplot(fig)