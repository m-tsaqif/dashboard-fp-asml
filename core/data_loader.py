"""Cached loaders for benchmark metrics, ablation ladder, curves, and XAI artifacts."""

from __future__ import annotations

import json
from typing import Any

import pandas as pd
import streamlit as st

from core.constants import ARTIFACTS_DIR


@st.cache_data(show_spinner=False)
def load_master_results() -> pd.DataFrame:
    return pd.read_csv(ARTIFACTS_DIR / "master_results.csv")


@st.cache_data(show_spinner=False)
def load_ablation_results() -> pd.DataFrame:
    return pd.read_csv(ARTIFACTS_DIR / "ablation_results.csv")


@st.cache_data(show_spinner=False)
def load_significance_tests() -> pd.DataFrame:
    return pd.read_csv(ARTIFACTS_DIR / "significance_tests.csv")


@st.cache_data(show_spinner=False)
def load_training_histories() -> pd.DataFrame:
    return pd.read_csv(ARTIFACTS_DIR / "training_histories.csv")


@st.cache_data(show_spinner=False)
def load_curves_and_xai() -> dict[str, Any]:
    return json.loads((ARTIFACTS_DIR / "curves_and_xai.json").read_text(encoding="utf-8"))
