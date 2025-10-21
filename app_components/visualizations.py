"""
Module: visualizations
----------------------

This module defines helper functions for generating matplotlib and
seaborn plots used in the Streamlit application. Keeping plotting
logic separate from the main app simplifies testing and reuse.

Functions
~~~~~~~~~
correlation_heatmap(df: pandas.DataFrame, target_col: str, top_n: int) -> matplotlib.figure.Figure
    Plot a correlation heatmap of the top ``n`` features most correlated with the target column.

feature_distribution(df: pandas.DataFrame, feature: str, target_col: str) -> matplotlib.figure.Figure
    Plot a histogram of a single feature split by the binary target.

confusion_matrix_plot(cm: numpy.ndarray, model_name: str) -> matplotlib.figure.Figure
    Plot a labelled confusion matrix.

metrics_table(metrics: dict) -> pandas.DataFrame
    Convert a metrics dictionary into a DataFrame suitable for display.
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import numpy as np
from typing import Dict


def correlation_heatmap(df: pd.DataFrame, target_col: str = 'Malware', top_n: int = 10):
    """Generate a correlation heatmap figure for the top correlated features.

    Parameters
    ----------
    df : pandas.DataFrame
        Processed DataFrame containing numeric features and the target column.
    target_col : str, default 'Malware'
        Name of the target column to compute correlations against.
    top_n : int, default 10
        Number of top features (by absolute correlation) to include.

    Returns
    -------
    matplotlib.figure.Figure
        The created figure object.
    """
    corr = df.corr()
    target_corr = corr[target_col].drop(target_col)
    top_features = target_corr.abs().sort_values(ascending=False).head(top_n).index.tolist()
    fig, ax = plt.subplots(figsize=(8, 6))
    sns.heatmap(df[top_features + [target_col]].corr(), annot=True, cmap='coolwarm', fmt='.2f', ax=ax)
    ax.set_title('Correlation heatmap of top features and ' + target_col)
    return fig


def feature_distribution(df: pd.DataFrame, feature: str, target_col: str = 'Malware'):
    """Plot the distribution of a feature split by the binary target.

    Parameters
    ----------
    df : pandas.DataFrame
        DataFrame containing the feature and target.
    feature : str
        Name of the feature to plot.
    target_col : str, default 'Malware'
        Name of the binary target column.

    Returns
    -------
    matplotlib.figure.Figure
        The created histogram figure.
    """
    fig, ax = plt.subplots(figsize=(6, 4))
    sns.histplot(data=df, x=feature, hue=target_col, bins=30, kde=True, element='step', ax=ax)
    ax.set_title(f'Distribution of {feature} by {target_col}')
    return fig


def confusion_matrix_plot(cm: np.ndarray, model_name: str):
    """Generate a confusion matrix heatmap.

    Parameters
    ----------
    cm : numpy.ndarray
        2x2 confusion matrix array.
    model_name : str
        Name of the model for the title.

    Returns
    -------
    matplotlib.figure.Figure
        The created figure object.
    """
    fig, ax = plt.subplots(figsize=(4, 3))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', cbar=False,
                xticklabels=['Benign', 'Malware'], yticklabels=['Benign', 'Malware'], ax=ax)
    ax.set_title(f'{model_name} Confusion Matrix')
    ax.set_ylabel('True label')
    ax.set_xlabel('Predicted label')
    return fig


def metrics_table(metrics: Dict[str, Dict[str, float]]) -> pd.DataFrame:
    """Convert a nested metrics dictionary into a DataFrame.

    Parameters
    ----------
    metrics : dict
        Dictionary keyed by model names containing metric dictionaries.

    Returns
    -------
    pandas.DataFrame
        Table with models as rows and metrics as columns.
    """
    return pd.DataFrame(metrics).T