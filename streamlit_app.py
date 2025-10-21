"""
Streamlit application for the AICS malware detection capstone project.

This app exposes a user‑friendly interface for malware analysts to upload
samples, obtain real‑time predictions, compare model performance, and
explore the underlying dataset. It leverages artefacts produced by the
training notebook (`capstone_malware_detection.ipynb`) and separates
concerns into reusable components defined in ``app_components``.
"""

from __future__ import annotations

import os
import sys
import pandas as pd
import numpy as np
import streamlit as st

# Ensure our modules are on the Python path when run via Docker
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
if CURRENT_DIR not in sys.path:
    sys.path.append(CURRENT_DIR)

from app_components.data_loader import load_dataset
from app_components.model_predictor import load_model
from app_components.visualizations import correlation_heatmap, feature_distribution, confusion_matrix_plot, metrics_table
from app_components.utils import load_metadata, format_metrics_table


@st.cache_resource
def get_predictor():
    """Load the model predictor with caching to avoid repeated disk I/O."""
    model_path = os.path.join(CURRENT_DIR, 'models', 'best_model.pkl')
    scaler_path = os.path.join(CURRENT_DIR, 'models', 'preprocessing_pipeline.pkl')
    meta_path = os.path.join(CURRENT_DIR, 'models', 'model_metadata.json')
    return load_model(model_path, scaler_path, meta_path)


@st.cache_data
def get_dataset():
    """Load the original dataset (without the identifier) for exploration."""
    # dataset is packaged within the project directory for exploration
    data_path = os.path.join(CURRENT_DIR, 'dataset_malwares.csv')
    df = pd.read_csv(data_path)
    if 'Name' in df.columns:
        df = df.drop(columns=['Name'])
    return df


def home_page(predictor):
    st.title("Malware Detection Dashboard")
    st.markdown(
        "This dashboard demonstrates an end‑to‑end machine learning system for detecting Windows malware. "
        "The underlying model was trained on a rich dataset of portable executable (PE) headers and engineered features. "
        "Use the navigation options on the left to analyse single files, run batch predictions, compare models, or explore the data."
    )
    # Display summary of best model metrics
    meta = predictor.metadata
    best_name = meta.get('best_model', '')
    metrics = meta.get('metrics', {}).get(best_name, {})
    st.subheader(f"Best Model: {best_name}")
    cols = st.columns(5)
    cols[0].metric('Accuracy', f"{metrics.get('accuracy', 0):.3f}")
    cols[1].metric('Precision', f"{metrics.get('precision', 0):.3f}")
    cols[2].metric('Recall', f"{metrics.get('recall', 0):.3f}")
    cols[3].metric('F1‑score', f"{metrics.get('f1', 0):.3f}")
    auc_val = metrics.get('auc', np.nan)
    cols[4].metric('AUC', f"{auc_val:.3f}" if not np.isnan(auc_val) else 'N/A')
    st.markdown("\nThe histogram‑based gradient boosting model achieves the highest F1‑score, balancing detection and false positives.")


def single_file_page(predictor):
    st.header("Single File Analysis")
    st.markdown(
        "Upload a CSV file containing one or more samples with the same feature columns used during training. "
        "The model will output a binary prediction for each sample (0=benign, 1=malware) along with a confidence score."
    )
    uploaded_file = st.file_uploader("Choose a CSV file", type=["csv"])
    if uploaded_file:
        try:
            df_upload = pd.read_csv(uploaded_file)
            # Obtain raw predictions and probabilities
            labels, probs = predictor.predict(df_upload)
            # Threshold slider
            st.sidebar.subheader("Classification Thresholds")
            low_th = st.sidebar.slider("Low threshold (benign)", 0.0, 0.49, 0.3, 0.01)
            high_th = st.sidebar.slider("High threshold (malware)", 0.5, 1.0, 0.7, 0.01)
            # Determine classification band
            classification = []
            for p in probs:
                if p >= high_th:
                    classification.append('Malware')
                elif p <= low_th:
                    classification.append('Benign')
                else:
                    classification.append('Escalate')
            result_df = df_upload.copy()
            result_df['Probability'] = probs
            result_df['AutoLabel'] = labels
            result_df['Classification'] = classification
            st.success("Prediction complete!")
            st.dataframe(result_df)
            # Show feature importance chart
            st.subheader("Top Feature Importances (global)")
            fi_df = predictor.get_feature_importance(top_n=10)
            if fi_df.empty:
                st.info("Feature importances are not available for this model.")
            else:
                st.table(fi_df)
        except Exception as e:
            st.error(f"Error processing file: {e}")
    else:
        st.info("Awaiting file upload...")


def batch_analysis_page(predictor):
    st.header("Batch Analysis")
    st.markdown(
        "Upload a CSV containing multiple samples to obtain aggregated malware predictions. "
        "Summary statistics of the batch are displayed along with per‑sample predictions if desired."
    )
    uploaded_file = st.file_uploader("Choose a CSV file", type=["csv"], key='batch')
    if uploaded_file:
        try:
            df_batch = pd.read_csv(uploaded_file)
            labels, probs = predictor.predict(df_batch)
            df_res = df_batch.copy()
            df_res['Prediction'] = labels
            df_res['Probability'] = probs
            # Compute summary statistics
            total = len(labels)
            malware_count = int(labels.sum())
            benign_count = total - malware_count
            st.write(f"Total samples: **{total}**")
            st.write(f"Predicted malware: **{malware_count}**")
            st.write(f"Predicted benign: **{benign_count}**")
            st.write(f"Malware prevalence: **{malware_count/total:.2%}**")
            st.dataframe(df_res)
        except Exception as e:
            st.error(f"Error processing file: {e}")
    else:
        st.info("Awaiting batch file upload...")


def model_comparison_page(predictor):
    st.header("Model Comparison")
    st.markdown("Compare evaluation metrics across all trained models. The table below summarises accuracy, precision, recall, F1 and AUC.")
    metrics = predictor.metadata.get('metrics', {})
    if metrics:
        df_metrics = format_metrics_table(metrics)
        st.dataframe(df_metrics)
    else:
        st.warning("No metrics available in metadata.")
    st.markdown("\nOnly the best model is deployed in this application. For deeper evaluation including confusion matrices please refer to the training notebook.")


def data_explorer_page(predictor):
    st.header("Data Explorer")
    st.markdown(
        "Visualise the underlying dataset to gain intuition into feature distributions and correlations. "
        "Select a feature from the dropdown to view its histogram split by class."
    )
    df = get_dataset()
    # Compute correlation heatmap for top features
    # Compute anomalies for interactive clustering
    @st.cache_data
    def compute_anomaly_flags(X):
        from sklearn.ensemble import IsolationForest
        from sklearn.cluster import KMeans
        from sklearn.svm import OneClassSVM
        from sklearn.metrics import pairwise_distances
        import numpy as np
        X_num = X.select_dtypes(include=np.number)
        iso = IsolationForest(contamination=0.1, n_estimators=100, random_state=42)
        iso_flag = (iso.fit_predict(X_num) == -1).astype(int)
        kmeans = KMeans(n_clusters=2, random_state=42, n_init=10)
        clusters = kmeans.fit_predict(X_num)
        dists = pairwise_distances(X_num, kmeans.cluster_centers_)
        dist_vals = dists[np.arange(len(X_num)), clusters]
        threshold = np.percentile(dist_vals, 90)
        k_flag = (dist_vals > threshold).astype(int)
        ocsvm = OneClassSVM(kernel='rbf', nu=0.1, gamma='scale', max_iter=200)
        oc_flag = (ocsvm.fit_predict(X_num) == -1).astype(int)
        consensus = ((iso_flag + k_flag + oc_flag) >= 2).astype(int)
        return pd.DataFrame({
            'IsoForest': iso_flag,
            'KMeans': k_flag,
            'OCSVM': oc_flag,
            'Consensus': consensus
        })

    # Interactive controls
    with st.expander("Correlation Heatmap"):
        fig1 = correlation_heatmap(df, target_col='Malware', top_n=10)
        st.pyplot(fig1)
    with st.expander("Feature Distribution"):
        feature = st.selectbox("Select feature", options=[c for c in df.columns if c != 'Malware'])
        fig2 = feature_distribution(df, feature, target_col='Malware')
        st.pyplot(fig2)
    with st.expander("Interactive Scatter (Plotly)"):
        import plotly.express as px
        num_cols = [c for c in df.columns if c != 'Malware']
        x_axis = st.selectbox("X axis", num_cols, index=0)
        y_axis = st.selectbox("Y axis", num_cols, index=1)
        # Optionally filter by a numeric feature
        filter_col = st.selectbox("Filter by feature", num_cols, index=2)
        min_val, max_val = float(df[filter_col].min()), float(df[filter_col].max())
        range_vals = st.slider(f"{filter_col} range", min_val, max_val, (min_val, max_val))
        df_filtered = df[(df[filter_col] >= range_vals[0]) & (df[filter_col] <= range_vals[1])]
        scatter_fig = px.scatter(df_filtered, x=x_axis, y=y_axis, color=df_filtered['Malware'].map({0:'Benign',1:'Malware'}),
                                 opacity=0.6, title=f'Scatter plot: {x_axis} vs {y_axis}')
        st.plotly_chart(scatter_fig, use_container_width=True)
    with st.expander("Anomaly Clustering (PCA)"):
        from sklearn.decomposition import PCA
        # Compute anomaly flags and PCA once
        flags = compute_anomaly_flags(df.drop(columns=['Malware']))
        X_num = df.drop(columns=['Malware']).select_dtypes(include=np.number)
        pca = PCA(n_components=2, random_state=42)
        pcs = pca.fit_transform(X_num)
        plot_df = pd.DataFrame({
            'PC1': pcs[:,0],
            'PC2': pcs[:,1],
            'Label': df['Malware'].map({0:'Benign',1:'Malware'}),
            'Consensus': flags['Consensus'].map({0:'Normal',1:'Anomaly'})
        })
        fig = px.scatter(plot_df, x='PC1', y='PC2', color='Consensus', symbol='Label',
                         title='PCA Projection with Consensus Anomaly Flags', opacity=0.7)
        st.plotly_chart(fig, use_container_width=True)


def about_page():
    st.header("About the Project")
    st.markdown(
        "This capstone project for the **AI in Cybersecurity** course integrates supervised and unsupervised learning "
        "approaches to detect malicious Windows executables. It covers the complete machine learning lifecycle from data "
        "collection and preprocessing through exploratory analysis, feature engineering, model training, evaluation and deployment.\n\n"
        "**Key Highlights**\n"
        "- Comprehensive exploration of PE header features and engineered ratios\n"
        "- Training of multiple classifiers with cross‑validation and comparison\n"
        "- Selection of the best model based on F1‑score and deployment readiness\n"
        "- Interactive Streamlit dashboard for single and batch analysis, data exploration, and model comparison\n"
        "- Modular code structure for maintainability and extensibility\n\n"
        "Built with ❤ by Antoine's AI assistant."
    )


def main():
    predictor = get_predictor()
    # Sidebar navigation
    st.sidebar.title("Navigation")
    choice = st.sidebar.radio(
        "Go to",
        (
            "Home",
            "Single File Analysis",
            "Batch Analysis",
            "Model Comparison",
            "Data Explorer",
            "About",
        ),
    )
    if choice == "Home":
        home_page(predictor)
    elif choice == "Single File Analysis":
        single_file_page(predictor)
    elif choice == "Batch Analysis":
        batch_analysis_page(predictor)
    elif choice == "Model Comparison":
        model_comparison_page(predictor)
    elif choice == "Data Explorer":
        data_explorer_page(predictor)
    else:
        about_page()


if __name__ == "__main__":
    main()