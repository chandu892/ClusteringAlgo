import streamlit as st

st.set_page_config(
    page_title="Clustering Algorithms",
    layout="wide"
)

st.title("Clustering Algorithms using Iris Dataset")

option = st.sidebar.selectbox(
    "Select Algorithm",
    [
        "K-Means",
        "Hierarchical Clustering",
        "DBSCAN",
        "Gaussian Mixture Model"
    ]
)

if option == "K-Means":
    from modules.kmeans import run
    run()

elif option == "Hierarchical Clustering":
    from modules.hierarchical import run
    run()

elif option == "DBSCAN":
    from modules.dbscan import run
    run()

elif option == "Gaussian Mixture Model":
    from modules.gmm import run
    run()