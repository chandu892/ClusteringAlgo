import streamlit as st
import matplotlib.pyplot as plt
import joblib
from sklearn.datasets import load_iris

def run():

    st.header("DBSCAN Clustering")

    iris = load_iris()
    X = iris.data[:, :2]

    model = joblib.load("models/dbscan.pkl")

    labels = model.fit_predict(X)

    fig, ax = plt.subplots()

    ax.scatter(
        X[:,0],
        X[:,1],
        c=labels
    )

    ax.set_title("DBSCAN Clustering")

    st.pyplot(fig)