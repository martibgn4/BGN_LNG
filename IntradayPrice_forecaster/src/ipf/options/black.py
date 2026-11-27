"""Black-76 on futures, vectorised. Time is in trading years (business days / 252),
the same clock as realised volatility, so implied and realised vol compare directly."""
from __future__ import annotations

import numpy as np
from scipy.special import ndtr
from scipy.stats import norm


def price(F, K, T, vol, cp, df=1.0):
    F, K, T, vol = map(np.asarray, (F, K, T, vol))
    s = vol * np.sqrt(np.maximum(T, 1e-12))
    d1 = (np.log(F / K) + 0.5 * s ** 2) / s
    d2 = d1 - s
    call = df * (F * ndtr(d1) - K * ndtr(d2))
    put = df * (K * ndtr(-d2) - F * ndtr(-d1))
    return np.where(np.asarray(cp) == "C", call, put)


def delta(F, K, T, vol, cp, df=1.0):
    s = vol * np.sqrt(np.maximum(T, 1e-12))
    d1 = (np.log(F / K) + 0.5 * s ** 2) / s
    return np.where(np.asarray(cp) == "C", df * ndtr(d1), df * (ndtr(d1) - 1))


def vega(F, K, T, vol, df=1.0):
    s = vol * np.sqrt(np.maximum(T, 1e-12))
    d1 = (np.log(F / K) + 0.5 * s ** 2) / s
    return df * F * norm.pdf(d1) * np.sqrt(T)


def implied_vol(px, F, K, T, cp, df=1.0, lo=1e-3, hi=5.0, it=60):
    """Bisection; NaN where the price is below intrinsic or above the bound."""
    px, F, K, T = map(lambda a: np.asarray(a, float), (px, F, K, T))
    a = np.full(px.shape, lo)
    b = np.full(px.shape, hi)
    for _ in range(it):
        m = 0.5 * (a + b)
        up = price(F, K, T, m, cp, df) > px
        b = np.where(up, m, b)
        a = np.where(up, a, m)
    iv = 0.5 * (a + b)
    intrinsic = np.where(np.asarray(cp) == "C", np.maximum(F - K, 0), np.maximum(K - F, 0)) * df
    bad = ~np.isfinite(px) | (px < intrinsic - 1e-9) | (iv > hi * 0.999) | (iv < lo * 1.001)
    return np.where(bad, np.nan, iv)
