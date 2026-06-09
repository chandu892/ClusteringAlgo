import streamlit as st
import matplotlib.pyplot as plt
import joblib
from sklearn.datasets import load_iris

def run():

    st.header("Gaussian Mixture Model")

    iris = load_iris()
    X = iris.data

    model = joblib.load("models/gmm.pkl")

    labels = model.predict(X)

    fig, ax = plt.subplots()

    ax.scatter(
        X[:,0],
        X[:,1],
        c=labels
    )

    ax.set_title("Gaussian Mixture Model")

    st.pyplot(fig)