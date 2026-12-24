"""Thread-bounded Optuna hyperparameter search on chronological inner validation slices."""

from __future__ import annotations

import lightgbm as lgb
import numpy as np
import optuna
from pydantic import BaseModel, ConfigDict
from sklearn.metrics import average_precision_score

from src.config import MAX_ALLOWED_CPU_JOBS
from src.models.lgbm import LGBMParams, split_temporal_train_tail
from src.runtime import configure_thread_caps, release_memory


class TuningResult(BaseModel):
    """Summary of a completed Optuna temporal hyperparameter search."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    best_params: LGBMParams
    best_val_pr_auc: float
    best_trial_number: int
    n_trials: int


def tune_lightgbm_optuna(
    x_train: np.ndarray,
    y_train: np.ndarray,
    *,
    categorical_indices: tuple[int, ...] = (),
    n_trials: int = 12,
    n_estimators: int = 350,
    early_stopping_rounds: int = 30,
    val_tail_fraction: float = 0.15,
    n_jobs: int = MAX_ALLOWED_CPU_JOBS,
    seed: int = 42,
) -> TuningResult:
    """Tune regularized LightGBM hyperparameters using chronological inner-tail PR-AUC.

    Runs Optuna sequentially (`study.optimize(..., n_jobs=1)`) while dedicating up to
    `n_jobs <= 6` threads to LightGBM inside each trial, preventing nested OpenMP
    thread oversubscription (e.g. 6 x 6 = 36 threads) on 8-core laptops.
    """
    if n_trials < 1:
        msg = f"n_trials must be >= 1, got {n_trials}"
        raise ValueError(msg)
    configure_thread_caps(n_jobs)

    x_fit, y_fit, x_val, y_val = split_temporal_train_tail(
        x_train,
        y_train,
        val_tail_fraction=val_tail_fraction,
    )
    cat_arg: list[int] | str = list(categorical_indices) if categorical_indices else "auto"

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    sampler = optuna.samplers.TPESampler(seed=seed)
    study = optuna.create_study(direction="maximize", sampler=sampler)

    def _objective(trial: optuna.Trial) -> float:
        max_depth = trial.suggest_int("max_depth", 4, 8)
        max_leaves_for_depth = min(96, (1 << max_depth) - 1)
        num_leaves = trial.suggest_int("num_leaves", 15, max(16, max_leaves_for_depth))

        candidate = LGBMParams(
            n_estimators=n_estimators,
            learning_rate=trial.suggest_float("learning_rate", 0.02, 0.10, log=True),
            num_leaves=num_leaves,
            max_depth=max_depth,
            min_child_samples=trial.suggest_int("min_child_samples", 20, 120),
            subsample=trial.suggest_float("subsample", 0.65, 0.95),
            subsample_freq=1,
            colsample_bytree=trial.suggest_float("colsample_bytree", 0.60, 0.95),
            reg_alpha=trial.suggest_float("reg_alpha", 0.1, 10.0, log=True),
            reg_lambda=trial.suggest_float("reg_lambda", 1.0, 25.0, log=True),
            scale_pos_weight=trial.suggest_float("scale_pos_weight", 1.5, 6.0),
            n_jobs=n_jobs,
            random_state=seed,
        )

        clf = lgb.LGBMClassifier(**candidate.to_lgbm_kwargs())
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
        best_iter = int(clf.best_iteration_ or n_estimators)
        trial.set_user_attr("best_params", candidate.model_dump())
        val_probs = clf.predict_proba(x_val, num_iteration=best_iter)[:, 1]
        score = float(average_precision_score(y_val, val_probs))

        del clf, val_probs
        release_memory()
        return score

    # Hard thread invariant: sequential study trials (n_jobs=1) x LightGBM (n_jobs<=6) <= 6 threads.
    study.optimize(_objective, n_trials=n_trials, n_jobs=1)
    release_memory()

    best_trial = study.best_trial
    best_params = LGBMParams.model_validate(best_trial.user_attrs["best_params"])
    return TuningResult(
        best_params=best_params,
        best_val_pr_auc=float(best_trial.value),
        best_trial_number=int(best_trial.number),
        n_trials=n_trials,
    )
