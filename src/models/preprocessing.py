"""Zero-Pandas Polars-to-Float32 feature matrix encoder with train-only vocabularies."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field

import numpy as np
import polars as pl

from src.data.schemas import TARGET_COLUMN

NON_FEATURE_COLUMNS: frozenset[str] = frozenset(
    {
        "TransactionID",
        "TransactionDT",
        TARGET_COLUMN,
    }
)


@dataclass
class TabularFeatureEncoder:
    """Deterministic columnar preprocessor mapping Polars frames to contiguous Float32 arrays.

    - Excludes identifier, raw epoch timestamp, and target columns.
    - Encodes string/categorical columns using integer codes 1..K learned strictly on
      the training split, reserving 0.0 for unseen out-of-vocabulary strings and NaN for
      missing values so LightGBM routes nulls natively.
    """

    feature_names: tuple[str, ...] = ()
    categorical_columns: tuple[str, ...] = ()
    categorical_indices: tuple[int, ...] = ()
    vocabularies: dict[str, dict[str, int]] = field(default_factory=dict)
    _fitted: bool = False

    def fit(self, train_df: pl.DataFrame) -> TabularFeatureEncoder:
        if train_df.is_empty():
            msg = "Cannot fit TabularFeatureEncoder on an empty DataFrame"
            raise ValueError(msg)

        selected_names: list[str] = []
        cat_cols: list[str] = []
        cat_indices: list[int] = []
        vocabs: dict[str, dict[str, int]] = {}

        for col_name, dtype in train_df.schema.items():
            if col_name in NON_FEATURE_COLUMNS or col_name.startswith("_"):
                continue

            col_idx = len(selected_names)
            if dtype in (pl.String, pl.Categorical, pl.Enum):
                cleaned = train_df.get_column(col_name).cast(pl.String).str.strip_chars()
                unique_vals = sorted(
                    val
                    for val in cleaned.drop_nulls().unique().to_list()
                    if isinstance(val, str) and val != ""
                )
                vocabs[col_name] = {token: code for code, token in enumerate(unique_vals, start=1)}
                selected_names.append(col_name)
                cat_cols.append(col_name)
                cat_indices.append(col_idx)
            elif dtype.is_numeric() or dtype == pl.Boolean:
                selected_names.append(col_name)
            else:
                msg = f"Unsupported feature column dtype for '{col_name}': {dtype}"
                raise TypeError(msg)

        if not selected_names:
            msg = "No valid feature columns found in training DataFrame"
            raise ValueError(msg)

        self.feature_names = tuple(selected_names)
        self.categorical_columns = tuple(cat_cols)
        self.categorical_indices = tuple(cat_indices)
        self.vocabularies = vocabs
        self._fitted = True
        return self

    def transform(self, df: pl.DataFrame) -> np.ndarray:
        if not self._fitted:
            msg = "TabularFeatureEncoder must be fitted before calling transform()"
            raise RuntimeError(msg)

        missing_cols = [c for c in self.feature_names if c not in df.columns]
        if missing_cols:
            msg = f"Input DataFrame missing expected feature columns: {missing_cols}"
            raise ValueError(msg)

        cat_set = set(self.categorical_columns)
        select_exprs: list[pl.Expr] = []
        for col_name in self.feature_names:
            if col_name in cat_set:
                mapping = self.vocabularies[col_name]
                cleaned = pl.col(col_name).cast(pl.String).str.strip_chars()
                encoded = (
                    pl.when(cleaned.is_null() | (cleaned == ""))
                    .then(pl.lit(None, dtype=pl.Float32))
                    .otherwise(
                        cleaned.replace_strict(mapping, default=0, return_dtype=pl.Int32).cast(
                            pl.Float32
                        )
                    )
                    .alias(col_name)
                )
                select_exprs.append(encoded)
            else:
                select_exprs.append(pl.col(col_name).cast(pl.Float32).alias(col_name))

        projected = df.select(select_exprs)
        matrix = projected.to_numpy()
        return np.ascontiguousarray(matrix, dtype=np.float32)

    def transform_single_dict(
        self,
        row_mapping: Mapping[str, float | int | str | None],
    ) -> np.ndarray:
        """Encode a single-transaction dictionary directly to a (1, F) Float32 array.

        Produces bit-for-bit identical output to `transform(1_row_polars_df)` while
        avoiding per-request Polars DataFrame construction overhead on low-latency APIs.
        """
        if not self._fitted:
            msg = "TabularFeatureEncoder must be fitted before calling transform_single_dict()"
            raise RuntimeError(msg)

        out = np.empty((1, len(self.feature_names)), dtype=np.float32)
        cat_set = set(self.categorical_columns)

        for idx, col_name in enumerate(self.feature_names):
            if col_name not in row_mapping:
                msg = f"Input mapping missing expected feature key: '{col_name}'"
                raise KeyError(msg)
            val = row_mapping[col_name]
            if col_name in cat_set:
                if val is None:
                    out[0, idx] = np.nan
                else:
                    cleaned = str(val).strip()
                    if cleaned == "":
                        out[0, idx] = np.nan
                    else:
                        out[0, idx] = np.float32(self.vocabularies[col_name].get(cleaned, 0))
            else:
                if val is None or isinstance(val, str):
                    out[0, idx] = np.nan if val is None else np.float32(float(val))
                else:
                    out[0, idx] = np.float32(val)
        return out

    def fit_transform(self, train_df: pl.DataFrame) -> np.ndarray:
        return self.fit(train_df).transform(train_df)


def extract_binary_target(df: pl.DataFrame, target_col: str = TARGET_COLUMN) -> np.ndarray:
    """Extract binary {0, 1} fraud target vector as contiguous Int32 NumPy array."""
    if target_col not in df.columns:
        msg = f"Target column '{target_col}' not found in DataFrame"
        raise ValueError(msg)
    series = df.get_column(target_col)
    if series.null_count() > 0:
        msg = f"Target column '{target_col}' contains {series.null_count()} null values"
        raise ValueError(msg)
    arr = np.ascontiguousarray(series.cast(pl.Int32).to_numpy(), dtype=np.int32)
    unique_vals = set(np.unique(arr).tolist())
    if not unique_vals.issubset({0, 1}):
        msg = f"Target column '{target_col}' must contain only {{0, 1}}, got {sorted(unique_vals)}"
        raise ValueError(msg)
    return arr
