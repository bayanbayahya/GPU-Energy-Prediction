"""Learning models: Ridge, Random Forest, XGBoost, MLP and the two-step run-time model.

Each model predicts log remaining energy (two-step: log remaining minutes), is tuned by 20 random-search trials with
3-fold cross-validation on the training jobs, has its prediction clipped to the training range, and is calibrated by
the ratio of true to predicted energy on 3-fold out-of-fold predictions of the training jobs. Test labels are never used.
"""
from __future__ import annotations

import numpy as np
from scipy.stats import loguniform, randint, uniform
from sklearn.base import clone
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold, RandomizedSearchCV, cross_val_predict
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor

ML = ["ridge", "random_forest", "xgboost", "mlp"]
EPS = 1e-3


def search_space(name: str, seed: int):
    if name == "ridge":
        return make_pipeline(StandardScaler(), Ridge()), {"ridge__alpha": loguniform(1e-3, 1e3)}
    if name == "random_forest":
        return RandomForestRegressor(random_state=seed, n_jobs=1), {
            "n_estimators": randint(100, 301), "max_depth": [None, 3, 4, 6, 8, 12], "min_samples_leaf": randint(1, 21),
            "max_features": uniform(0.3, 0.7)}
    if name in ("xgboost", "two_step"):
        return XGBRegressor(random_state=seed, n_jobs=1, verbosity=0), {
            "n_estimators": randint(100, 601), "max_depth": randint(2, 7), "learning_rate": loguniform(0.01, 0.3),
            "subsample": uniform(0.6, 0.4), "colsample_bytree": uniform(0.6, 0.4), "min_child_weight": randint(1, 11)}
    if name == "mlp":
        return make_pipeline(StandardScaler(), MLPRegressor(max_iter=2000, early_stopping=True, random_state=seed)), {
            "mlpregressor__hidden_layer_sizes": [(16, 8), (32, 16), (64, 32)],
            "mlpregressor__alpha": loguniform(1e-5, 1e-1), "mlpregressor__learning_rate_init": loguniform(1e-4, 1e-2)}
    raise ValueError(name)


def tune(name, X, y, seed, n_trials):
    est, space = search_space(name, seed)
    s = RandomizedSearchCV(est, space, n_iter=n_trials, cv=KFold(3, shuffle=True, random_state=seed),
                           scoring="neg_mean_absolute_error", random_state=seed, n_jobs=-1)
    s.fit(X, y)
    oof = cross_val_predict(clone(s.best_estimator_), X, y, cv=KFold(3, shuffle=True, random_state=seed))
    return s, np.clip(oof, y.min(), y.max())


def fit_ml(name, tr, te, feats, seed, n_trials, target="e_rem"):
    """Returns calibrated predictions, uncalibrated predictions, the calibration factor and the chosen settings."""
    y = np.log(tr[target] + EPS)
    s, oof = tune(name, tr[feats], y, seed, n_trials)
    ratio = float((tr[target] + EPS).sum() / np.exp(oof).sum())
    raw = np.exp(np.clip(s.predict(te[feats]), y.min(), y.max()))
    return np.clip(raw * ratio - EPS, 0, None), np.clip(raw - EPS, 0, None), ratio, s.best_params_


def fit_two_step(tr, te, feats, seed, n_trials, target="e_rem", minutes="rem_minutes", power="p_mean"):
    """Predicts remaining minutes, multiplies by early power, calibrates on training jobs. Also returns the predicted
    remaining minutes (uncalibrated), used for the run-time error analysis of experiment 3."""
    y = np.log(tr[minutes])
    s, oof = tune("two_step", tr[feats], y, seed, n_trials)
    ratio = float(tr[target].sum() / (tr[power] * np.exp(oof) / 60 / 1000).sum())
    pred_min = np.exp(np.clip(s.predict(te[feats]), y.min(), y.max()))
    return te[power].to_numpy() * pred_min / 60 / 1000 * ratio, ratio, s.best_params_, pred_min
