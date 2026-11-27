"""Models fitted on the feature matrix. All share fit(X, y) / predict(X).

The runner hands them a volatility-scaled target (y / trailing vol) so that one
loss treats calm and stressed days alike; it rescales the predictions.
Hyperparameters are fixed a priori (config-free on purpose, logged in
docs/modelling_log.md D-006). Nothing is tuned on test folds.

  zero         no-change forecast (the benchmark; also the futures' own forecast)
  mean         training-sample mean (drift)
  tod_mean     mean by local hour, shrunk towards zero
  ar_own       OLS on the instrument's own lagged changes only
  ou           spread mean-reversion: OLS on the 1-day and 5-day level z-scores
  ridge        ridge on every feature, alpha picked on a time-ordered validation tail
  lgbm         gradient-boosted trees, early-stopped on the validation tail
  ens          average of ridge and lgbm predictions (formed in the runner)
"""
from __future__ import annotations

import numpy as np
import pandas as pd


class Zero:
    name = "zero"

    def fit(self, X, y):
        return self

    def predict(self, X):
        return np.zeros(len(X))


class Mean:
    name = "mean"

    def fit(self, X, y):
        self.mu = float(np.mean(y))
        return self

    def predict(self, X):
        return np.full(len(X), self.mu)


class TodMean:
    """Hourly mean with shrinkage n/(n+k) towards zero."""
    name = "tod_mean"

    def __init__(self, k: float = 500.0):
        self.k = k

    def _hour(self, X):
        return np.round(np.arctan2(X["tod_sin"], X["tod_cos"]) / (2 * np.pi) * 24) % 24

    def fit(self, X, y):
        g = pd.DataFrame({"h": self._hour(X).to_numpy(), "y": y}).groupby("h").y
        self.tab = (g.sum() / (g.count() + self.k)).to_dict()
        return self

    def predict(self, X):
        return self._hour(X).map(self.tab).fillna(0.0).to_numpy()


class _Linear:
    """Standardise, median-impute, ridge with alpha chosen on the last 20% of train."""
    cols: list[str] | None = None
    alphas = (1.0, 10.0, 100.0, 1000.0, 10000.0)

    def _select(self, X):
        return X if self.cols is None else X[[c for c in self.cols if c in X.columns]]

    def _prep(self, X):
        Z = (self._select(X) - self.mu) / self.sd
        return Z.clip(-6, 6).fillna(0.0).to_numpy()

    @staticmethod
    def _solve(Z, y, a):
        n, p = Z.shape
        return np.linalg.solve(Z.T @ Z + a * np.eye(p), Z.T @ y)

    def fit(self, X, y):
        Xs = self._select(X)
        self.mu = Xs.median()
        self.sd = Xs.std().replace(0, 1).fillna(1)
        Z = self._prep(X)
        ym = float(np.mean(y)) if self.intercept else 0.0
        yc = y - ym
        cut = int(len(y) * 0.8)
        best = (np.inf, self.alphas[0])
        for a in self.alphas:
            b = self._solve(Z[:cut], yc[:cut], a)
            err = np.mean((yc[cut:] - Z[cut:] @ b) ** 2)
            if err < best[0]:
                best = (err, a)
        self.alpha = best[1]
        self.b = self._solve(Z, yc, self.alpha)
        self.ym = ym
        return self

    def predict(self, X):
        return self._prep(X) @ self.b + self.ym


class Ridge(_Linear):
    name = "ridge"
    intercept = False


class AROwn(_Linear):
    name = "ar_own"
    intercept = False
    alphas = (1.0,)

    def fit(self, X, y):
        self.cols = [c for c in X.columns if c.startswith("d_")]
        return super().fit(X, y)


class OU(_Linear):
    name = "ou"
    intercept = False
    cols = ["z_1d", "z_5d"]
    alphas = (1.0,)


class LGBM:
    name = "lgbm"
    DEFAULT = dict(objective="huber", alpha=2.0, learning_rate=0.03, num_leaves=15,
                   min_data_in_leaf=200, feature_fraction=0.7, bagging_fraction=0.7,
                   bagging_freq=1, lambda_l2=10.0, verbose=-1, num_threads=8)

    def __init__(self, seed: int = 7, max_rounds: int = 600, **params):
        self.seed = seed
        self.max_rounds = max_rounds
        self.params = {**self.DEFAULT, **params, "seed": seed}

    def fit(self, X, y):
        import lightgbm as lgb
        cat = [c for c in X.columns if c == "inst"]
        cut = int(len(y) * 0.85)
        dtr = lgb.Dataset(X.iloc[:cut], y[:cut], categorical_feature=cat or "auto")
        dva = lgb.Dataset(X.iloc[cut:], y[cut:], categorical_feature=cat or "auto")
        self.m = lgb.train(self.params, dtr, num_boost_round=self.max_rounds, valid_sets=[dva],
                           callbacks=[lgb.early_stopping(50, verbose=False)])
        self.best = self.m.best_iteration or 1
        # Refit on all training data with the chosen number of rounds.
        self.m = lgb.train(self.params, lgb.Dataset(X, y, categorical_feature=cat or "auto"),
                           num_boost_round=max(self.best, 1))
        return self

    def predict(self, X):
        return self.m.predict(X)


class ExtraTrees:
    """Randomised trees, heavily regularised (min leaf 300); NaN imputed with medians."""
    name = "xtrees"

    def __init__(self, n_estimators: int = 300, min_samples_leaf: int = 300, max_features: float = 0.5,
                 seed: int = 7):
        self.kw = dict(n_estimators=n_estimators, min_samples_leaf=min_samples_leaf,
                       max_features=max_features, random_state=seed, n_jobs=8)

    def fit(self, X, y):
        from sklearn.ensemble import ExtraTreesRegressor
        self.med = X.median()
        self.m = ExtraTreesRegressor(**self.kw).fit(X.fillna(self.med).fillna(0.0), np.clip(y, -6, 6))
        return self

    def predict(self, X):
        return self.m.predict(X.fillna(self.med).fillna(0.0))


class RidgeA(_Linear):
    """Ridge with a fixed alpha (for hyperparameter search)."""
    name = "ridge_a"
    intercept = False

    def __init__(self, alpha: float = 100.0):
        self.alphas = (alpha,)


REGISTRY = {m.name: m for m in (Zero, Mean, TodMean, AROwn, OU, Ridge, LGBM, ExtraTrees, RidgeA)}


def make(name: str, **params):
    return REGISTRY[name](**params)


def default_models(kind: str) -> list[str]:
    base = ["zero", "mean", "tod_mean", "ar_own", "ridge", "lgbm"]
    if kind in ("calendar", "ratio"):
        base.insert(4, "ou")
    return base
