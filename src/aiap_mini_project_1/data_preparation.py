import logging
import re
from typing import Any, Dict

# Related third-party imports
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

class DataPreparation:
    def __init__(self, config: Dict[str, Any]):
        """
        Initializes the DataPreparation class with a configuration dictionary.

        Args:
        -----
        config (Dict[str, Any]): Configuration dictionary containing parameters for data cleaning and preprocessing.
        """
        self.config = config
        self.preprocessor = self._create_preprocessor()

    def clean_data(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Cleans the input DataFrame by performing several preprocessing steps.

        Args:
        -----
        df (pd.DataFrame): The input DataFrame containing the raw data.

        Returns:
        --------
        pd.DataFrame: The cleaned DataFrame.
        """
        logging.info("Starting data cleaning.")
        df.drop(columns=["ID", "URL", "self_reference_min_shares", "self_reference_max_shares", "self_reference_avg_shares", "kw_min_min", "kw_max_min", "kw_avg_min", "kw_min_max", "kw_max_max", "kw_avg_max", "kw_min_avg", "kw_avg_avg"], inplace=True)
        df["num_hrefs"]= df["num_hrefs"].fillna(0)
        df["num_self_hrefs"]= df["num_self_hrefs"].fillna(0)
        df["num_imgs"]= df["num_imgs"].fillna(0)
        df["num_videos"]= df["num_videos"].fillna(0)
        df["data_channel"]= df["data_channel"].fillna("Others")
        df["is_weekday"] = df["weekday"].apply(lambda x: 1 if x in ["monday", "tuesday", "wednesday", "thursday", "friday"] else 0)
        df.drop(columns=["weekday"], inplace=True)
        rows_without_content_or_media = (
            df["n_tokens_content"].eq(0)
            & df["num_videos"].eq(0)
            & df["num_imgs"].eq(0)
        ).fillna(False)
        removed_rows = int(rows_without_content_or_media.sum())
        df = df.loc[~rows_without_content_or_media].copy()
        logging.info(
            "Removed %d rows with no tokens, videos, or images.", removed_rows
        )
        df["log1p_comments"] = np.log1p(df["n_comments"])
        df["log1p_shares"] = np.log1p(df["shares"])
        df["log1p_hrefs"] = np.log1p(df["num_hrefs"])
        df["log1p_self_hrefs"] = np.log1p(df["num_self_hrefs"])
        df["log1p_tokens_content"] = np.log1p(df["n_tokens_content"])
        df.drop(columns=["n_comments", "shares", "num_hrefs", "num_self_hrefs", "n_tokens_content"], inplace=True)
        logging.info("Data cleaning completed.")
        return df

    def _create_preprocessor(self) -> ColumnTransformer:
        """
        Creates a preprocessor pipeline for transforming numerical, nominal features.

        Returns:
        --------
        sklearn.compose.ColumnTransformer: A ColumnTransformer object for preprocessing the data.
        """
        numerical_transformer = Pipeline(steps=[("scaler", StandardScaler())])
        nominal_transformer = Pipeline(
            steps=[("onehot", OneHotEncoder(handle_unknown="ignore"))]
        )
        preprocessor = ColumnTransformer(
            transformers=[
                ("num", numerical_transformer, self.config["numerical_features"]),
                ("nom", nominal_transformer, self.config["nominal_features"])
            ],
            remainder="passthrough",
            n_jobs=-1,
        )
        return preprocessor

    
    