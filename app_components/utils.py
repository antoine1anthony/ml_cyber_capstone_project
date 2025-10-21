"""
Utility functions for the malware capstone project.

This module collects miscellaneous helpers used by the Streamlit
application for loading metadata and formatting outputs.
"""

from __future__ import annotations

import json
from typing import Dict, Any
import pandas as pd


def load_metadata(path: str) -> Dict[str, Any]:
    """Load model metadata from a JSON file.

    Parameters
    ----------
    path : str
        Path to the metadata JSON file.

    Returns
    -------
    dict
        Parsed metadata dictionary.
    """
    with open(path, 'r') as f:
        return json.load(f)


def format_metrics_table(metrics: Dict[str, Dict[str, float]]) -> pd.DataFrame:
    """Convert metrics dictionary into a tidy DataFrame.

    Parameters
    ----------
    metrics : dict
        Nested dictionary keyed by model names with metrics as inner keys.

    Returns
    -------
    pandas.DataFrame
        DataFrame with model names as rows and metric names as columns.
    """
    return pd.DataFrame(metrics).T