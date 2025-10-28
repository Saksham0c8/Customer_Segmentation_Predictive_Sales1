import streamlit as st
import pandas as pd
import numpy as np
from sklearn.cluster import KMeans
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
import matplotlib.pyplot as plt
import seaborn as sns

st.set_page_config(page_title="Customer Segmentation & Predictive Sales", layout="wide")
st.title("🧠 Customer Segmentation with Predictive Sales")

# Upload CSV
uploaded_file = st.file_uploader("📂 Upload your customer dataset (CSV format)", type=["csv"])

if uploaded_file is not None:
    data = pd.read_csv(uploaded_file)
    st.subheader("📊 Dataset Preview")
    st.write(data.head())

    # Data summary
    st.markdown("### 🔍 Data Summary")
    st.write(data.describe())

    # Choose features for clustering
    st.markdown("### ⚙️ Choose Features for Clustering")
    features = st.multiselect("Select columns for clustering:", data.columns)
    
    if len(features) >= 2:
        X = data[features]

        # K-Means Clustering
        st.markdown("### 🎯 K-Means Clustering")
        k = st.slider("Select number of clusters (K):", 2, 10, 3)
        kmeans = KMeans(n_clusters=k, random_state=42)
        data['Cluster'] = kmeans.fit_predict(X)

        st.success(f"✅ Clustering completed with {k} clusters")
        st.write(data.head())

        # Cluster Plot
        fig, ax = plt.subplots()
        sns.scatterplot(x=features[0], y=features[1], hue='Cluster', data=data, palette='tab10', s=70)
        plt.title("Customer Clusters")
        st.pyplot(fig)

        # Regression Section
        st.markdown("### 📈 Predictive Sales (Linear Regression)")
        target = st.selectbox("Select target column (sales):", data.columns)
        input_features = st.multiselect("Select input features for regression:", data.columns, default=[features[0]])

        if st.button("Run Regression"):
            X = data[input_features]
            y = data[target]

            X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
            model = LinearRegression()
            model.fit(X_train, y_train)
            y_pred = model.predict(X_test)

            # Metrics
            st.write("Model Score (R²):", round(model.score(X_test, y_test), 3))

            # Plot Actual vs Predicted
            fig2, ax2 = plt.subplots()
            plt.scatter(y_test, y_pred, color='blue', edgecolor='black', alpha=0.7)
            plt.plot([y.min(), y.max()], [y.min(), y.max()], 'r--', lw=2)
            plt.xlabel("Actual Sales")
            plt.ylabel("Predicted Sales")
            plt.title("Actual vs Predicted Sales")
            st.pyplot(fig2)
