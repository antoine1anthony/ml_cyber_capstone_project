"""
Module: data_loader
-------------------

This module provides functions for loading malware datasets, performing
feature engineering consistent with the training pipeline, and
preprocessing new samples for inference. It encapsulates all data
manipulation logic so that the Streamlit application and training
scripts can share a common implementation.

Functions
~~~~~~~~~
load_dataset(path: str) -> pandas.DataFrame
    Load a CSV dataset from disk. Drops the high‑cardinality `Name`
    identifier if present.

compute_extra_features(df: pandas.DataFrame) -> pandas.DataFrame
    Derive engineered features such as entropy ranges, size ratios and
    boolean indicators that were used during training.

prepare_input(df: pandas.DataFrame, scaler: sklearn.BaseEstimator,
              feature_names: list[str]) -> pandas.DataFrame
    Apply feature engineering and scaling to new samples so they match
    the feature ordering expected by the trained model.
"""

from __future__ import annotations

import pandas as pd
import numpy as np
from typing import List, Optional


def load_dataset(path: str) -> pd.DataFrame:
    """Load a CSV malware dataset from the specified path.

    Parameters
    ----------
    path : str
        File path to the CSV. Can be an absolute or relative path.

    Returns
    -------
    pandas.DataFrame
        Loaded DataFrame with the identifier column removed if present.
    """
    df = pd.read_csv(path)
    # Drop identifier if it exists
    if 'Name' in df.columns:
        df = df.drop(columns=['Name'])
    return df


def compute_extra_features(df: pd.DataFrame) -> pd.DataFrame:
    """Compute engineered features on a copy of the provided DataFrame.

    The training pipeline generated several additional features based on
    relationships between original columns. This function replicates those
    computations for new data. It does not modify the input in place.

    Parameters
    ----------
    df : pandas.DataFrame
        DataFrame containing the original numeric features. The target
        column 'Malware' may or may not be present; it will be ignored.

    Returns
    -------
    pandas.DataFrame
        A new DataFrame including the engineered features.
    """
    temp = df.copy()
    # Avoid KeyError when columns are missing by filling with zeros
    def safe_get(col):
        return temp[col] if col in temp.columns else 0

    temp['Entropy_Range'] = safe_get('SectionMaxEntropy') - safe_get('SectionMinEntropy')
    temp['Rawsize_Ratio'] = (safe_get('SectionMaxRawsize') + 1) / (safe_get('SectionMinRawsize') + 1)
    temp['Virtualsize_Ratio'] = (safe_get('SectionMaxVirtualsize') + 1) / (safe_get('SectionMinVirtualsize') + 1)
    temp['Physical_Virtual_Ratio'] = (safe_get('SectionMaxPhysical') + 1) / (safe_get('SectionMaxVirtual') + 1)
    temp['SuspiciousImport_Bool'] = (safe_get('SuspiciousImportFunctions') > 0).astype(int)
    temp['SuspiciousName_Bool'] = (safe_get('SuspiciousNameSection') > 0).astype(int)
    return temp


def prepare_input(
    df: pd.DataFrame,
    scaler,
    feature_names: List[str],
    include_target: bool = False,
) -> pd.DataFrame:
    """Preprocess a DataFrame for model inference.

    This function computes the engineered features, drops the target
    column if present, reorders the columns to match the order used in
    training, and applies the provided scaler. The result can be fed
    directly into a trained classifier.

    Parameters
    ----------
    df : pandas.DataFrame
        Input DataFrame containing raw features and optionally a target.
    scaler : sklearn.BaseEstimator
        Fitted scaler used during training. If None, no scaling is applied.
    feature_names : list[str]
        List of feature names in the order expected by the model. This
        should correspond to the keys in model_metadata.json.
    include_target : bool, default False
        If False, drop the 'Malware' column; if True, retain it for
        evaluation purposes.

    Returns
    -------
    pandas.DataFrame
        Preprocessed and scaled features ready for prediction.
    """
    # Remove identifier and compute engineered features
    df_proc = compute_extra_features(df)
    # Drop target if not requested
    if not include_target and 'Malware' in df_proc.columns:
        df_proc = df_proc.drop(columns=['Malware'])
    # Reorder columns to match training order; unknown columns are dropped
    df_proc = df_proc.reindex(columns=feature_names, fill_value=0)
    # Apply scaling if scaler is provided
    if scaler is not None:
        scaled = scaler.transform(df_proc)
        df_proc = pd.DataFrame(scaled, columns=feature_names)
    return df_proc


def preprocess_new_samples(df: pd.DataFrame, scaler, feature_names: List[str]) -> pd.DataFrame:
    """Convenience wrapper to preprocess new samples for model inference.

    This function wraps ``prepare_input`` to make the intended usage explicit
    in downstream code and to provide a clear API for the Streamlit app.

    Parameters
    ----------
    df : pandas.DataFrame
        Raw input features for one or more samples. Must contain all
        features used in training; unknown columns will be dropped.
    scaler : sklearn.BaseEstimator or ColumnTransformer
        Preprocessing object fitted on training data. If it is a
        ColumnTransformer, scaling will be skipped and the pipeline
        contained within the model will handle preprocessing.
    feature_names : list[str]
        Ordered list of feature names expected by the model.

    Returns
    -------
    pandas.DataFrame
        Transformed feature matrix ready for prediction.
    """
    # Use the same logic as in prepare_input: if scaler is a ColumnTransformer
    # skip scaling because the model pipeline includes it.
    apply_scaler = scaler
    if scaler is not None and hasattr(scaler, 'transformers_'):
        apply_scaler = None
    return prepare_input(df, apply_scaler, feature_names, include_target=False)