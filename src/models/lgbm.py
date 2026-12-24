"""Regularized LightGBM fraud classifier trainer with chronological early stopping and n_jobs<=6."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

import lightgbm as lgb
import numpy as np
from pydantic import BaseModel, ConfigDict, Field
from sklearn.metrics import average_precision_score

from src.config import MAX_ALLOWED_CPU_JOBS, EnginePolicy
from src.runtime import configure_thread_caps, release_memory

ModelRole = Literal["champion", "challenger"]


class LGBMParams(BaseModel):
    """Validated LightGBM hyperparameters enforcing the laptop 6-thread ceiling."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    n_estimators: int = Field(default=450, ge=10, le=3000)
    learning_rate: float = Field(default=0.045, gt=0.001, le=0.5)
    num_leaves: int = Field(default=31, ge=7, le=255)
    max_depth: int = Field(default=6, ge=2, le=16)
    min_child_samples: int = Field(default=50, ge=5, le=2000)
    subsample: float = Field(default=0.80, gt=0.1, le=1.0)
    subsample_freq: int = Field(default=1, ge=0, le=10)
    colsample_bytree: float = Field(default=0.80, gt=0.1, le=1.0)
    reg_alpha: float = Field(default=1.0, ge=0.0, le=100.0)
    reg_lambda: float = Field(default=5.0, ge=0.0, le=200.0)
    scale_pos_weight: float = Field(default=3.5, ge=1.0, le=50.0)
    n_jobs: int = Field(default=MAX_ALLOWED_CPU_JOBS, ge=1, le=MAX_ALLOWED_CPU_JOBS)
    random_state: int = Field(default=42, ge=0)

    def to_lgbm_kwargs(self) -> dict[str, Any]:
        return {
            "objective": "binary",
            "n_estimators": self.n_estimators,
            "learning_rate": self.learning_rate,
            "num_leaves": self.num_leaves,
            "max_depth": self.max_depth,
            "min_child_samples": self.min_child_samples,
            "subsample": self.subsample,
            "subsample_freq": self.subsample_freq,
            "colsample_bytree": self.colsample_bytree,
            "reg_alpha": self.reg_alpha,
            "reg_lambda": self.reg_lambda,
            "scale_pos_weight": self.scale_pos_weight,
            "n_jobs": self.n_jobs,
            "random_state": self.random_state,
            "deterministic": True,
            "force_row_wise": True,
            "verbosity": -1,
        }


def champion_params_from_policy(policy: EnginePolicy) -> LGBMParams:
    return LGBMParams(
        n_estimators=policy.models.n_estimators,
        learning_rate=policy.models.champion_learning_rate,
        num_leaves=policy.models.champion_num_leaves,
        max_depth=6,
        min_child_samples=50,
        subsample=0.80,
        subsample_freq=1,
        colsample_bytree=0.80,
        reg_alpha=1.0,
        reg_lambda=5.0,
        scale_pos_weight=policy.models.champion_scale_pos_weight,
        n_jobs=policy.hardware.n_jobs,
        random_state=policy.project.random_seed,
    )


def challenger_params_from_policy(policy: EnginePolicy) -> LGBMParams:
    return LGBMParams(
        n_estimators=policy.models.n_estimators,
        learning_rate=policy.models.challenger_learning_rate,
        num_leaves=policy.models.challenger_num_leaves,
        max_depth=8,
        min_child_samples=75,
        subsample=0.75,
        subsample_freq=1,
        colsample_bytree=0.70,
        reg_alpha=2.0,
        reg_lambda=10.0,
        scale_pos_weight=policy.models.challenger_scale_pos_weight,
        n_jobs=policy.hardware.n_jobs,
        random_state=policy.project.random_seed + 17,
    )


def split_temporal_train_tail(
    x_train: np.ndarray,
    y_train: np.ndarray,
    *,
    val_tail_fraction: float = 0.15,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Slice chronologically ordered train matrix into inner-fit prefix and validation tail."""
    n_rows = len(x_train)
    if n_rows != len(y_train):
        msg = f"x_train ({n_rows}) and y_train ({len(y_train)}) row count mismatch"
        raise ValueError(msg)
    if n_rows < 50:
        msg = f"Need at least 50 rows for temporal inner train/val split, got {n_rows}"
        raise ValueError(msg)
    if not (0.05 <= val_tail_fraction <= 0.40):
        msg = f"val_tail_fraction must be in [0.05, 0.40], got {val_tail_fraction}"
        raise ValueError(msg)

    cut = round(n_rows * (1.0 - val_tail_fraction))
    x_fit = x_train[:cut]
    y_fit = y_train[:cut]
    x_val = x_train[cut:]
    y_val = y_train[cut:]

    if int(np.sum(y_fit)) == 0 or int(np.sum(y_val)) == 0:
        msg = "Both inner train prefix and temporal validation tail require >= 1 positive fraud row"
        raise ValueError(msg)
    return x_fit, y_fit, x_val, y_val


@dataclass
class TrainedLGBMModel:
    """Fitted LightGBM classifier bundled with best early-stopped iteration metadata."""

    role: ModelRole
    params: LGBMParams
    classifier: lgb.LGBMClassifier
    feature_names: tuple[str, ...]
    categorical_indices: tuple[int, ...]
    best_iteration: int
    inner_val_pr_auc: float

    def predict_raw_proba(self, x_matrix: np.ndarray) -> np.ndarray:
        """Predict uncalibrated Float32 fraud probabilities at the early-stopped tree count."""
        configure_thread_caps(self.params.n_jobs)
        probs = self.classifier.predict_proba(
            x_matrix,
            num_iteration=self.best_iteration,
        )[:, 1]
        return np.ascontiguousarray(probs, dtype=np.float32)

    def top_feature_importances(self, top_k: int = 15) -> list[tuple[str, float]]:
        """Return top-k normalized gain feature importances."""
        gains = self.classifier.booster_.feature_importance(importance_type="gain")
        total_gain = float(np.sum(gains))
        if total_gain <= 0.0:
            norm_gains = [0.0 for _ in gains]
        else:
            norm_gains = [float(g) / total_gain for g in gains]

        ranked = sorted(
            zip(self.feature_names, norm_gains, strict=True),
            key=lambda pair: pair[1],
            reverse=True,
        )
        return ranked[:top_k]


def train_lightgbm_temporal(
    x_train: np.ndarray,
    y_train: np.ndarray,
    *,
    feature_names: tuple[str, ...],
    categorical_indices: tuple[int, ...] = (),
    params: LGBMParams | None = None,
    role: ModelRole = "champion",
    val_tail_fraction: float = 0.15,
    early_stopping_rounds: int = 40,
) -> TrainedLGBMModel:
    """Fit regularized LightGBM using chronological inner-tail PR-AUC early stopping."""
    active_params = params or LGBMParams()
    configure_thread_caps(active_params.n_jobs)

    x_fit, y_fit, x_val, y_val = split_temporal_train_tail(
        x_train,
        y_train,
        val_tail_fraction=val_tail_fraction,
    )

    clf = lgb.LGBMClassifier(**active_params.to_lgbm_kwargs())
    cat_arg: list[int] | str = list(categorical_indices) if categorical_indices else "auto"

    clf.fit(
        x_fit,
        y_fit,
        eval_X=x_val,
        eval_y=y_val,
        eval_metric="average_precision",
        categorical_feature=cat_arg,
        callbacks=[
            lgb.early_stopping(
                stopping_rounds=early_stopping_rounds,
                first_metric_only=True,
                verbose=False,
            )
        ],
    )

    best_iter = int(clf.best_iteration_ or active_params.n_estimators)
    val_probs = clf.predict_proba(x_val, num_iteration=best_iter)[:, 1]
    val_pr_auc = float(average_precision_score(y_val, val_probs))

    del x_fit, y_fit, x_val, y_val, val_probs
    release_memory()

    return TrainedLGBMModel(
        role=role,
        params=active_params,
        classifier=clf,
        feature_names=feature_names,
        categorical_indices=categorical_indices,
        best_iteration=best_iter,
        inner_val_pr_auc=val_pr_auc,
    )
