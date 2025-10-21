"""
Module: model_predictor
----------------------

This module wraps the trained malware classification model and provides
high‑level functions for loading model artefacts, computing predictions
on new data, and exposing feature importances for interpretability.

Classes
~~~~~~~
ModelPredictor
    Encapsulates a fitted scikit‑learn pipeline and associated scaler and
    metadata. Provides methods to load from disk, predict on incoming
    samples, and retrieve feature importance scores.

Functions
~~~~~~~~~
load_model(model_path: str, scaler_path: str, metadata_path: str) -> ModelPredictor
    Convenience function to instantiate a ModelPredictor from saved
    artefacts.
"""

from __future__ import annotations

import json
import os
from typing import Tuple, Optional, Dict, List

import joblib
import numpy as np
import pandas as pd

from .data_loader import prepare_input


class ModelPredictor:
    """Wrapper around a trained malware detection pipeline.

    Parameters
    ----------
    model
        A fitted scikit‑learn Pipeline or estimator capable of `predict` and
        optionally `predict_proba`.
    scaler
        A fitted preprocessing scaler used to normalise features. Can be
        ``None`` if scaling is not required.
    metadata
        A dictionary loaded from ``model_metadata.json`` containing the
        feature ordering and evaluation metrics.
    """

    def __init__(self, model, scaler, metadata: Dict):
        self.model = model
        self.scaler = scaler
        self.metadata = metadata
        self.feature_names: List[str] = metadata.get('feature_names', [])

    def predict(self, df: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray]:
        """Predict malware labels and probabilities for an input DataFrame.

        Parameters
        ----------
        df : pandas.DataFrame
            Raw input DataFrame with features matching those used in
            training. Additional columns are ignored.

        Returns
        -------
        tuple of ndarray
            ``(pred_labels, pred_proba)`` where ``pred_labels`` are
            binary predictions (0=benign, 1=malware) and ``pred_proba``
            are the corresponding probabilities of the positive class.
        """
        # Preprocess data
        # Determine whether to apply external scaler. If the loaded scaler is a
        # ColumnTransformer (with attr `transformers_`) it likely contains the
        # full preprocessing pipeline used in training and should not be
        # applied again here because the model pipeline already includes it.
        scaler = self.scaler
        if scaler is not None and hasattr(scaler, 'transformers_'):
            scaler_to_use = None
        else:
            scaler_to_use = scaler
        processed = prepare_input(df, scaler_to_use, self.feature_names, include_target=False)
        # Predict labels using the full pipeline (preprocessor + classifier)
        labels = self.model.predict(processed)
        # Predict probabilities if available; otherwise return labels as probabilities
        try:
            proba = self.model.predict_proba(processed)[:, 1]
        except Exception:
            proba = labels.astype(float)
        return labels, proba

    def get_feature_importance(self, top_n: int = 10) -> pd.DataFrame:
        """Return a DataFrame of the top ``n`` features by importance.

        For tree‑based models this method uses the ``feature_importances_``
        attribute. For linear models it falls back to the absolute value of
        coefficients. If neither are available an empty DataFrame is
        returned.

        Parameters
        ----------
        top_n : int
            Number of top features to return.

        Returns
        -------
        pandas.DataFrame
            DataFrame with ``feature`` and ``importance`` columns sorted
            descending by importance.
        """
        clf = self.model.named_steps.get('clf', self.model)
        importances = None
        if hasattr(clf, 'feature_importances_'):
            importances = clf.feature_importances_
        elif hasattr(clf, 'coef_'):
            # For multiclass (unlikely here) take absolute coefficients
            coefs = np.asarray(clf.coef_)
            importances = np.mean(np.abs(coefs), axis=0)
        if importances is None:
            # Fall back to metadata importances if available
            meta_importances = self.metadata.get('feature_importances')
            if meta_importances:
                df_imp = pd.DataFrame(meta_importances)
                return df_imp.head(top_n)
            return pd.DataFrame(columns=['feature', 'importance'])
        imp_df = pd.DataFrame({
            'feature': self.feature_names,
            'importance': importances
        })
        return imp_df.sort_values(by='importance', ascending=False).head(top_n).reset_index(drop=True)


def load_model(model_path: str, scaler_path: Optional[str], metadata_path: str) -> ModelPredictor:
    """Load a ModelPredictor from disk.

    Parameters
    ----------
    model_path : str
        Path to the pickled model pipeline.
    scaler_path : str or None
        Path to the pickled scaler. If None, scaling is assumed to be
        included in the model pipeline.
    metadata_path : str
        Path to the JSON metadata file.

    Returns
    -------
    ModelPredictor
        An instance of the wrapper ready for inference.
    """
    model = joblib.load(model_path)
    scaler = joblib.load(scaler_path) if scaler_path and os.path.exists(scaler_path) else None
    with open(metadata_path, 'r') as f:
        metadata = json.load(f)
    return ModelPredictor(model, scaler, metadata)