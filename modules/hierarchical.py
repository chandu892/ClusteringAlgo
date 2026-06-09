import streamlit as st
import matplotlib.pyplot as plt
from sklearn.datasets import load_iris
from scipy.cluster.hierarchy import dendrogram
from scipy.cluster.hierarchy import linkage

def run():

    st.header("Hierarchical Clustering")

    iris = load_iris()
    X = iris.data

    linked = linkage(
        X,
        method="ward"
    )

    fig, ax = plt.subplots(
        figsize=(10,5)
    )

    dendrogram(
        linked,
        ax=ax
    )

    ax.set_title(
        "Hierarchical Clustering Dendrogram"
    )

    st.pyplot(fig)