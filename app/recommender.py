from typing import List, Optional
import re

import numpy as np
import pandas as pd
from scipy.sparse import hstack
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.impute import SimpleImputer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


class ProductSimilarityEngine:
    """
    Product similarity engine for the SAP technical exercise.

    The engine uses a hybrid feature representation built from:
    - brand
    - colour
    - sales_price
    - weight
    - rating
    - product_name
    - meta_keywords
    - image availability

    Cosine similarity is used to find the nearest products.
    """

    def __init__(self, df: pd.DataFrame):
        self.raw_df = df.copy()
        self.df = self._prepare_dataframe(df)

        self.product_ids = self.df["uniq_id"].tolist()
        self.id_to_index = {
            product_id: index for index, product_id in enumerate(self.product_ids)
        }

        self.feature_matrix = self._build_feature_matrix()

    def _parse_float(self, value) -> Optional[float]:
        """
        Convert messy numeric values into floats.

        Examples:
            "₹1,299" -> 1299.0
            "$19.99" -> 19.99
            5.0 -> 5.0
            NaN -> None
        """
        if pd.isna(value):
            return None

        if isinstance(value, (int, float)):
            return float(value)

        text = str(value).replace(",", "")
        matches = re.findall(r"\d+(?:\.\d+)?", text)

        if not matches:
            return None

        return float(matches[0])

    def _ensure_column(self, df: pd.DataFrame, column_name: str, default_value=None):
        """
        Add a missing column with a default value.

        This makes the code robust if the dataset schema changes slightly.
        """
        if column_name not in df.columns:
            df[column_name] = default_value

    def _prepare_dataframe(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Clean and normalize product data before feature extraction.
        """
        df = df.copy()

        required_columns = [
            "uniq_id",
            "brand",
            "colour",
            "sales_price",
            "weight",
            "rating",
            "product_name",
            "meta_keywords",
            "image_urls__small",
            "medium",
            "large",
        ]

        for column in required_columns:
            self._ensure_column(df, column)

        numeric_columns = ["sales_price", "weight", "rating"]

        for column in numeric_columns:
            df[column] = df[column].apply(self._parse_float)

        categorical_columns = ["brand", "colour"]

        for column in categorical_columns:
            df[column] = (
                df[column]
                .fillna("unknown")
                .astype(str)
                .str.lower()
                .str.strip()
            )

        text_columns = ["product_name", "meta_keywords"]

        df["text_features"] = (
            df[text_columns]
            .fillna("")
            .astype(str)
            .agg(" ".join, axis=1)
            .str.lower()
        )

        df["has_image"] = (
            df[["image_urls__small", "medium", "large"]]
            .notna()
            .any(axis=1)
            .astype(int)
        )

        return df

    def _build_feature_matrix(self):
        """
        Build a sparse feature matrix for all products.

        Structured features and text features are combined into one matrix.
        """
        categorical_features = ["brand", "colour"]
        numeric_features = ["sales_price", "weight", "rating", "has_image"]

        categorical_pipeline = Pipeline(
            steps=[
                (
                    "onehot",
                    OneHotEncoder(handle_unknown="ignore", min_frequency=5),
                )
            ]
        )

        numeric_pipeline = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
            ]
        )

        structured_preprocessor = ColumnTransformer(
            transformers=[
                ("categorical", categorical_pipeline, categorical_features),
                ("numeric", numeric_pipeline, numeric_features),
            ],
            remainder="drop",
        )

        structured_features = structured_preprocessor.fit_transform(self.df)

        text_vectorizer = TfidfVectorizer(
            max_features=5000,
            stop_words="english",
            ngram_range=(1, 2),
            min_df=2,
        )

        text_features = text_vectorizer.fit_transform(self.df["text_features"])

        feature_matrix = hstack(
            [
                structured_features * 1.0,
                text_features * 0.7,
            ]
        ).tocsr()

        return feature_matrix

    def find_similar_products(self, product_id: str, num_similar: int) -> List[str]:
        """
        Return the most similar product IDs for the given product_id.

        Args:
            product_id: The product uniq_id.
            num_similar: Number of similar products to return.

        Returns:
            List of similar product IDs.
        """
        if product_id not in self.id_to_index:
            raise KeyError(f"Product ID not found: {product_id}")

        if num_similar <= 0:
            raise ValueError("num_similar must be greater than 0")

        query_index = self.id_to_index[product_id]
        query_vector = self.feature_matrix[query_index]

        similarities = cosine_similarity(query_vector, self.feature_matrix).ravel()

        # Exclude the original product from its own recommendations.
        similarities[query_index] = -np.inf

        ranked_indices = np.argsort(similarities)[::-1]

        similar_product_ids = []

        for index in ranked_indices:
            similar_product_ids.append(self.product_ids[index])

            if len(similar_product_ids) == num_similar:
                break

        return similar_product_ids