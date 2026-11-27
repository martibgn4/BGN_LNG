"""Historical out-of-the-money CBOT corn options from Bloomberg: settlement, open interest and
settlement-implied vol for the front N option months.

Output: one row per (date, option month, call/put, strike) for every option that is out of the
money on that date. Columns ``px_settle``, ``open_int`` and ``ivol_settle``. The defaults are the
front 6 standard months, strikes 300..600 c/bu in steps of 5, and every trading day from 2023-09-01.

Definitions
-----------
* Option months. CBOT corn has standard months (H K N U Z) and serial months (F G J M Q V X).
  By default only the standard months count toward the front N (the desk's choice, 2026-11-19),
  so the front 6 span about 14 months.
  - ``--include-serials`` adds the serial months.
  - A serial option exercises into the next standard future: Jan/Feb into Mar, Apr into May,
    Jun into Jul, Aug into Sep, and Oct/Nov into Dec.
* Front N on date d: the N option months that are still alive on d (expiry >= d) and already
  listed on d, ordered by expiry.
  - "Listed" is the first date Bloomberg has a price for any strike of that month.
  - Standard months are listed years ahead, so "listed" only matters with serials. Serials are
    listed irregularly: about 3 months ahead in 2023-25 and up to 6 months ahead in 2026, so no
    fixed rule is assumed.
* OTM: a call whose strike is above the underlying futures settlement that day, or a put whose
  strike is below it. The test is strict, so an exactly at-the-money strike counts as neither.
* roll_day: True on any trading day whose front-N set differs from the previous trading day's.
  That is the day after the front option expires. With --include-serials it can also be the day a
  new serial is listed. expiry_day: True on the front option's last trading day.
* open_int: Bloomberg OPEN_INT, which is stamped on the trade date it belongs to.
  - Checked on 7 contracts against daily volume (2024-26): day-on-day OI changes never exceed that
    day's volume, but do so on 5-30% of days with a one-day shift.
  - Bloomberg also stamps OI on some exchange holidays. Those dates have no settlement and drop out.
  - NaN means Bloomberg has no value, which is usually a strike nobody holds yet.
* ivol_settle: Black-76 implied vol of the settlement price, in % like Bloomberg's IVOL fields.
  - Inputs: the underlying futures settlement, T = calendar days to option expiry / 365, and
    discounting at the 3-month T-bill yield (USGG3M Index).
  - CBOT corn options are American, but for OTM options on futures the early-exercise premium is
    negligible.
  - NaN on expiry day (T = 0) and where the settlement is outside Black-76 bounds.
  - Checked 2026-11-18 on 18 front options: within 0.07 vol points of Bloomberg's live IVOL_LAST
    at the median, 0.6 at most.
  - Values above ~60% are a tick artefact. In the 2023-26 pull every such row (2.1%) settles at
    0.25c or less, with a median of 4 days to expiry.
  - Bloomberg's own IVOL_MID cannot be used: for corn options it is a live value only, with no
    history (0 points on 2018-26 contracts, checked 2026-11-19).

Coverage: no options before 2019 (verified on the Terminal 2026-11-19)
----------------------------------------------------------------------
Option tickers carry a one-digit year. Once a newer contract reuses the digit, Bloomberg gives the
older options no ticker: "C H4C" is now Mar-24 and "C Z8C" is Dec-28.
- None of these return anything for 2010-2018 options: two-digit names ("C H14C 450 Comdty"),
  other name formats, instrument search, or OPT_CHAIN on the expired futures.
- The only exceptions are months whose newer twin is not listed yet; Sep-18 is one.
- Contracts from 2019 onwards resolve.
- Before the big request, run() moves the start date past any option month it cannot resolve.
  If nothing is left, it stops with an error.
- What Bloomberg does keep for 2014-18 is on the futures: OPEN_INT, and implied vol by moneyness
  (e.g. 30DAY_IMPVOL_90.0%MNY_DF).

Bloomberg requests: 3 in total
------------------------------
1. ``bdp``: OPT_EXPIRE_DT and OPT_UNDL_TICKER for each candidate option month. Three probe strikes
   are sent per month, so a month resolves even if one strike was never listed.
2. ``bdh``: settlement history of the underlying futures, plus the T-bill yield.
3. ``bdh``: PX_SETTLE and OPEN_INT for every candidate option ticker, in one request.
   - A strike is a candidate only if it can be OTM while its month is near the front: a call above
     the lowest underlying price in that window, a put below the highest.
   - That filter drops roughly a third of the strike grid before anything is requested.

Raw pulls are cached under ``output/cache/<config hash>/``. A rerun with the same settings
makes no Bloomberg request; ``--refresh`` forces a new pull.

Other conventions
-----------------
* Options keep the one-digit year after expiry: "C H4C 475 Comdty" is Mar-24.
* Futures switch to two digits once expired ("C H24 Comdty"); live ones use one ("C H7 Comdty").
  The underlying is taken from OPT_UNDL_TICKER, which already gives the right form.
* Option and futures prices are in US cents per bushel, the same unit as the strikes.
* PX_LAST equals PX_SETTLE on this history (checked on 5 contracts).
* A settlement of 0 appears only on a contract's own expiry day, when OTM options settle at 0.
* Strikes that were never listed (far strikes for deferred months, which are listed every 10c)
  just return no data and are skipped.

Run from the BGN_LNG root:

    python -m Data.corn_options.corn_otm_options --start 2023-09-01 --end 2026-11-18
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
from contextlib import contextmanager, nullcontext
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd
from scipy.special import ndtr

MONTH_CODES = "FGHJKMNQUVXZ"  # Jan..Dec
MONTH_ABBR = ("Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec")

OUT_DIR = Path(__file__).resolve().parent / "output"

# xbbg 0.10.3 stops reading a response after `max_timeouts` *cumulative* waits of `timeout` ms and
# returns what it has so far, without raising. Its default (500 ms x 20 = 10 s) can truncate a
# request with thousands of tickers silently, so allow up to 10 minutes. These cannot be passed
# as bdh(timeout=...) kwargs: 0.10.3 then forwards `timeout` twice and raises a TypeError.
# _patient_xbbg() sets them on the pipeline config instead.
BBG_TIMEOUT_KW = {"timeout": 5000, "max_timeouts": 120}

EARLY = pd.Timestamp("1900-01-01")  # "listed since forever"


@dataclass(frozen=True)
class PullConfig:
    root: str = "C"
    start: str = "2023-09-01"
    end: str | None = None  # None = last business day before today (avoids intraday values)
    strike_min: float = 300.0
    strike_max: float = 600.0
    strike_step: float = 5.0
    n_front: int = 6
    include_serials: bool = False  # True: serial months (F G J M Q V X) count toward the front N
    standard_months: str = "HKNUZ"
    price_field: str = "PX_SETTLE"  # options and futures; the OTM test uses the futures' value
    extra_fields: tuple[str, ...] = ("OPEN_INT",)  # pulled for options in the same request
    rate_ticker: str = "USGG3M Index"  # PX_LAST in %, discounting for ivol_settle
    probe_strikes: tuple[float, ...] = (400.0, 450.0, 500.0)
    horizon_months: int = 36  # option months generated past `end` before the bdp filters them

    @property
    def start_ts(self) -> pd.Timestamp:
        return pd.Timestamp(self.start)

    @property
    def end_ts(self) -> pd.Timestamp:
        if self.end:
            return pd.Timestamp(self.end)
        return pd.Timestamp.today().normalize() - pd.offsets.BDay(1)

    @property
    def option_fields(self) -> list[str]:
        return list(dict.fromkeys([self.price_field, *self.extra_fields]))

    @property
    def price_col(self) -> str:
        return self.price_field.lower()

    @property
    def strikes(self) -> np.ndarray:
        n = int(round((self.strike_max - self.strike_min) / self.strike_step))
        return np.round(self.strike_min + self.strike_step * np.arange(n + 1), 6)

    def cache_key(self) -> str:
        d = asdict(self) | {"end": self.end_ts.strftime("%Y-%m-%d")}
        return hashlib.sha1(json.dumps(d, sort_keys=True, default=str).encode()).hexdigest()[:10]


# --------------------------------------------------------------------------------------------
# Bloomberg access
# --------------------------------------------------------------------------------------------


@contextmanager
def _patient_xbbg():
    """Give xbbg's bdp/bdh pipelines BBG_TIMEOUT_KW for the duration of the block."""
    from xbbg.core import pipeline as pl

    names = ("historical_pipeline_config", "reference_pipeline_config")
    orig = {n: getattr(pl, n) for n in names}
    try:
        for n, f in orig.items():
            setattr(pl, n, lambda f=f: dataclasses.replace(f(), **BBG_TIMEOUT_KW))
        yield
    finally:
        for n, f in orig.items():
            setattr(pl, n, f)


class Bloomberg:
    """Thin wrapper over ``xbbg.blp`` that logs every request it sends."""

    def __init__(self, blp=None):
        self._real = blp is None
        if blp is None:
            from xbbg import blp
        self.blp = blp
        self.requests: list[tuple[str, int]] = []

    def _ctx(self):
        return _patient_xbbg() if self._real else nullcontext()

    def bdp(self, tickers: list[str], flds: list[str]) -> pd.DataFrame:
        self.requests.append(("bdp", len(tickers)))
        with self._ctx():
            out = self.blp.bdp(tickers, flds)
        out.columns = [str(c).lower() for c in out.columns]
        return out

    def bdh(self, tickers: list[str], flds: list[str], start: pd.Timestamp,
            end: pd.Timestamp) -> pd.DataFrame:
        """Long frame: date, ticker, one lower-case column per field."""
        self.requests.append(("bdh", len(tickers)))
        with self._ctx():
            raw = self.blp.bdh(tickers, flds, start.strftime("%Y-%m-%d"), end.strftime("%Y-%m-%d"))
        return _bdh_to_long(raw, flds)


def _bdh_to_long(raw: pd.DataFrame, flds: list[str]) -> pd.DataFrame:
    """xbbg bdh output (columns ticker x field, index of datetime.date) -> date, ticker, fields."""
    cols = ["date", "ticker"] + [f.lower() for f in flds]
    if raw is None or raw.empty:
        return pd.DataFrame(columns=cols).astype({"date": "datetime64[ns]", "ticker": object})
    df = raw.copy()
    df.index = pd.DatetimeIndex(pd.to_datetime(df.index), name="date")
    df.columns = pd.MultiIndex.from_arrays([df.columns.get_level_values(0).astype(str),
                                            df.columns.get_level_values(1).astype(str).str.lower()])
    long = df.stack(level=0, future_stack=True)
    long.index.names = ["date", "ticker"]
    long = long.apply(pd.to_numeric, errors="coerce").dropna(how="all").reset_index()
    for c in cols:
        if c not in long:
            long[c] = np.nan
    return long[cols].sort_values(["ticker", "date"]).reset_index(drop=True)


# --------------------------------------------------------------------------------------------
# Tickers and option months
# --------------------------------------------------------------------------------------------


def fmt_strike(k: float) -> str:
    return f"{float(k):g}"  # 475.0 -> "475", 302.5 -> "302.5"


def option_ticker(root: str, code: str, cp: str, strike: float) -> str:
    """('C', 'H7', 'C', 475) -> 'C H7C 475 Comdty'. One-letter roots are padded to two."""
    return f"{root:<2}{code}{cp} {fmt_strike(strike)} Comdty"


def option_month_table(cfg: PullConfig) -> pd.DataFrame:
    """Every calendar option month from the start month to `horizon_months` past the end."""
    periods = pd.period_range(cfg.start_ts.to_period("M"),
                              cfg.end_ts.to_period("M") + cfg.horizon_months, freq="M")
    rows = []
    for p in periods:
        letter = MONTH_CODES[p.month - 1]
        if not cfg.include_serials and letter not in cfg.standard_months:
            continue
        rows.append({"label": f"{MONTH_ABBR[p.month - 1]}{p.year % 100:02d}",
                     "code": f"{letter}{p.year % 10}", "year": p.year, "month": p.month,
                     "standard": letter in cfg.standard_months})
    return pd.DataFrame(rows).set_index("label")


def _month_start(df: pd.DataFrame) -> pd.Series:
    return pd.to_datetime(pd.DataFrame({"year": df["year"], "month": df["month"], "day": 1})).set_axis(df.index)


def fetch_option_meta(bbg: Bloomberg, cfg: PullConfig, months: pd.DataFrame) -> pd.DataFrame:
    """Expiry date and underlying futures ticker per option month (one bdp request).

    Only months whose ticker resolves to the intended contract are returned. The one-digit year
    means "C H4C" can point to a different decade: a corn option expires in the month before its
    contract month (serials: within the two months before), so anything else is dropped.
    """
    probe = {option_ticker(cfg.root, months.at[lbl, "code"], "C", k): lbl
             for lbl in months.index for k in cfg.probe_strikes}
    ref = bbg.bdp(list(probe), ["OPT_EXPIRE_DT", "OPT_UNDL_TICKER"])
    if ref.empty:
        raise RuntimeError("bdp returned nothing for the option months; is the Terminal logged in?")
    ref = ref.assign(label=ref.index.map(probe)).dropna(subset=["opt_expire_dt", "opt_undl_ticker"])
    first = ref.groupby("label")[["opt_expire_dt", "opt_undl_ticker"]].first()

    meta = months.join(first, how="inner")
    meta["expiry"] = pd.to_datetime(meta["opt_expire_dt"])
    undl = meta["opt_undl_ticker"].astype(str).str.strip()
    meta["underlying"] = undl.where(undl.str.endswith(" Comdty"), undl + " Comdty")
    ms = _month_start(meta)
    ok = (meta["expiry"] >= ms - pd.DateOffset(months=2)) & (meta["expiry"] < ms)
    cols = ["code", "year", "month", "standard", "expiry", "underlying"]
    return meta.loc[ok, cols].sort_values("expiry")


def usable_start(cfg: PullConfig, months: pd.DataFrame, meta: pd.DataFrame,
                 today: pd.Timestamp) -> pd.Timestamp:
    """First date from which every option month that can be front-N has a Bloomberg ticker.

    A month that has already expired in reality but did not resolve has no ticker, and it would be
    in the front N on dates up to its expiry. Dates up to the end of the month before its contract
    month (an upper bound on its expiry) are therefore dropped. A month that did not resolve and
    has not expired yet is simply not listed, which is fine.
    """
    exp_bound = _month_start(months) - pd.Timedelta(days=1)
    missing = ~months.index.isin(meta.index) & (exp_bound < today) & (exp_bound >= cfg.start_ts)
    if not missing.any():
        return cfg.start_ts
    new_start = exp_bound[missing].max() + pd.Timedelta(days=1)
    lost = ", ".join(months.index[missing])
    if new_start > cfg.end_ts:
        raise RuntimeError(
            f"Bloomberg has no ticker for these option months: {lost}. Their one-digit ticker now "
            f"points to a later contract, so {cfg.start_ts.date()}..{cfg.end_ts.date()} cannot be "
            f"pulled (see 'Coverage' in the module docstring).")
    print(f"WARNING: Bloomberg has no ticker for {lost}. Start moved from {cfg.start_ts.date()} "
          f"to {new_start.date()}.")
    return new_start


# --------------------------------------------------------------------------------------------
# Front months, roll flags, OTM selection, implied vol (pure functions, no Bloomberg)
# --------------------------------------------------------------------------------------------


def front_months(dates: pd.DatetimeIndex, months: pd.DataFrame, n: int) -> pd.DataFrame:
    """Front-n option months per date.

    `months` is indexed by label and has `expiry` and `listed` columns. A month counts on date d
    when expiry >= d and listed <= d; months are ranked by expiry. Returns columns date, label,
    front (1..n), ordered by date then front.
    """
    m = months.sort_values("expiry")
    exp = m["expiry"].to_numpy(dtype="datetime64[ns]")
    lst = m["listed"].to_numpy(dtype="datetime64[ns]")
    d = pd.DatetimeIndex(dates).to_numpy(dtype="datetime64[ns]")[:, None]
    alive = (exp[None, :] >= d) & (lst[None, :] <= d)
    rank = np.cumsum(alive, axis=1)
    di, mi = np.nonzero(alive & (rank <= n))
    return pd.DataFrame({"date": pd.DatetimeIndex(dates)[di], "label": m.index[mi],
                         "front": rank[di, mi]})


def pull_window(dates: pd.DatetimeIndex, months: pd.DataFrame, n: int) -> pd.DataFrame:
    """(date, label) pairs that can be front-n, before listing dates are known.

    Standard months (H K N U Z) are listed years ahead, so on any date the n-th listed month expires
    no later than the n-th alive standard month. Every alive month up to that expiry is kept.
    Listing dates come from the option data itself, so this bound sets what is pulled.
    A fixed calendar depth is not enough: in 2024 only 1-2 serials were listed and the 6th listed
    month was at times the 11th calendar month.
    """
    std = front_months(dates, months[months["standard"]].assign(listed=EARLY), n)
    std = std[std["front"] == n]  # dates with fewer than n standard months known: no cutoff
    cutoff = std.set_index("date")["label"].map(months["expiry"]).reindex(dates)
    allm = front_months(dates, months.assign(listed=EARLY), len(months))
    allm["expiry"] = allm["label"].map(months["expiry"])
    keep = allm["expiry"] <= allm["date"].map(cutoff).fillna(pd.Timestamp.max)
    return allm.loc[keep, ["date", "label", "front"]].reset_index(drop=True)


def roll_flags(dates: pd.DatetimeIndex, months: pd.DataFrame, n: int) -> pd.DataFrame:
    """Per trading date: roll_day, expiry_day and the front_1..front_n labels.

    The business day before the sample is evaluated too, so that the first date can be a roll day.
    A month first seen on the first sample date may well have been listed earlier, so it is treated
    as listed on that previous day as well; otherwise day 1 would always show as a roll.
    """
    dates = pd.DatetimeIndex(dates)
    m = months.copy()
    m.loc[m["listed"] <= dates[0], "listed"] = EARLY
    all_dates = dates.insert(0, dates[0] - pd.offsets.BDay(1))
    fr = front_months(all_dates, m, n)

    sets = fr.groupby("date")["label"].agg(tuple).to_dict()
    seq = [sets.get(d, ()) for d in all_dates]
    roll = [seq[i] != seq[i - 1] for i in range(1, len(seq))]

    wide = fr.pivot(index="date", columns="front", values="label").reindex(dates)
    wide.columns = [f"front_{c}" for c in wide.columns]
    front1_expiry = wide["front_1"].map(months["expiry"])
    out = pd.DataFrame({"roll_day": roll, "expiry_day": front1_expiry.eq(dates.to_series()).to_numpy()},
                       index=dates)
    return out.join(wide).rename_axis("date")


def candidate_tickers(cfg: PullConfig, window: pd.DataFrame, meta: pd.DataFrame,
                      fut: pd.DataFrame) -> pd.DataFrame:
    """Option tickers that can be OTM on some day of their month's window.

    window: date, label rows (the superset of days each month is near the front).
    Calls: strike > min underlying in the window. Puts: strike < max underlying in the window.
    """
    strikes = cfg.strikes
    rows = []
    for label, g in window.groupby("label"):
        und = meta.at[label, "underlying"]
        if und not in fut.columns:
            continue
        f = fut[und].reindex(pd.DatetimeIndex(g["date"])).dropna()
        if f.empty:
            continue
        code = meta.at[label, "code"]
        for cp, ks in (("C", strikes[strikes > f.min()]), ("P", strikes[strikes < f.max()])):
            rows += [{"ticker": option_ticker(cfg.root, code, cp, k), "label": label,
                      "put_call": cp, "strike": float(k)} for k in ks]
    return pd.DataFrame(rows, columns=["ticker", "label", "put_call", "strike"])


def listing_dates(opt: pd.DataFrame, cands: pd.DataFrame, price_col: str) -> pd.Series:
    """First date with a price for any strike of each option month."""
    first = opt.dropna(subset=[price_col]).groupby("ticker")["date"].min()
    return first.groupby(first.index.map(cands.set_index("ticker")["label"])).min().rename("listed")


def black76_price(F, K, T, r, sigma, is_call):
    sd = sigma * np.sqrt(T)
    d1 = (np.log(F / K) + 0.5 * sd * sd) / sd
    d2 = d1 - sd
    df = np.exp(-r * T)
    call = df * (F * ndtr(d1) - K * ndtr(d2))
    put = df * (K * ndtr(-d2) - F * ndtr(-d1))
    return np.where(is_call, call, put)


def black76_iv(price, F, K, T, r, is_call, lo: float = 1e-4, hi: float = 5.0,
               iters: int = 80) -> np.ndarray:
    """Vectorised Black-76 implied vol (as a decimal) by bisection. NaN where it is undefined."""
    price, F, K, T, r = (np.asarray(x, dtype=float) for x in (price, F, K, T, r))
    is_call = np.asarray(is_call, dtype=bool)
    df = np.exp(-r * T)
    intrinsic = df * np.where(is_call, np.maximum(F - K, 0), np.maximum(K - F, 0))
    upper = df * np.where(is_call, F, K)
    ok = (T > 0) & np.isfinite(price) & np.isfinite(F) & (F > 0) & (price > intrinsic) & (price < upper)
    Ts = np.where(ok, T, 1.0)
    a, b = np.full(price.shape, lo), np.full(price.shape, hi)
    for _ in range(iters):
        mid = 0.5 * (a + b)
        too_high = black76_price(F, K, Ts, r, mid, is_call) > price
        b = np.where(too_high, mid, b)
        a = np.where(too_high, a, mid)
    iv = 0.5 * (a + b)
    iv[~ok | (iv >= hi * 0.999) | (iv <= lo * 1.001)] = np.nan
    return iv


def build_otm_table(opt: pd.DataFrame, cands: pd.DataFrame, front: pd.DataFrame,
                    meta: pd.DataFrame, fut: pd.DataFrame, flags: pd.DataFrame,
                    rate: pd.Series, cfg: PullConfig) -> pd.DataFrame:
    """Long table of OTM settlements, OI and implied vol for the front-N months."""
    price_col = cfg.price_col
    px = opt.dropna(subset=[price_col])
    px = px.merge(cands, on="ticker", how="inner").merge(front, on=["date", "label"], how="inner")
    px = px.merge(meta[["code", "expiry", "underlying"]], left_on="label", right_index=True)
    und = (fut.rename_axis("date").reset_index()
           .melt(id_vars="date", var_name="underlying", value_name="underlying_px").dropna())
    px = px.merge(und, on=["date", "underlying"], how="inner")
    otm = (((px["put_call"] == "C") & (px["strike"] > px["underlying_px"]))
           | ((px["put_call"] == "P") & (px["strike"] < px["underlying_px"])))
    px = px[otm].merge(flags[["roll_day", "expiry_day"]], left_on="date", right_index=True)
    px["days_to_expiry"] = (px["expiry"] - px["date"]).dt.days

    # rate: T-bill yield in %, carried forward over days the Treasury market is shut but CBOT is not
    r = rate.reindex(rate.index.union(flags.index)).sort_index().ffill().bfill()
    r = px["date"].map(r).fillna(0.0).to_numpy() / 100.0
    px["ivol_settle"] = 100 * black76_iv(px[price_col], px["underlying_px"], px["strike"],
                                         px["days_to_expiry"] / 365.0, r, px["put_call"] == "C")

    px = px.rename(columns={"label": "contract", "code": "option_code"})
    value_cols = [c.lower() for c in cfg.option_fields]
    cols = ["date", "roll_day", "expiry_day", "front", "contract", "option_code", "expiry",
            "days_to_expiry", "underlying", "underlying_px", "put_call", "strike", "ticker",
            *value_cols, "ivol_settle"]
    return px[cols].sort_values(["date", "front", "put_call", "strike"]).reset_index(drop=True)


# --------------------------------------------------------------------------------------------
# Orchestration
# --------------------------------------------------------------------------------------------


def _list_hash(items: list[str]) -> str:
    return hashlib.sha1("\n".join(items).encode()).hexdigest()[:10]


def _cached(path: Path, fetch: Callable[[], pd.DataFrame], use_cache: bool) -> pd.DataFrame:
    if use_cache and path.exists():
        return pd.read_parquet(path)
    df = fetch()
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(path)
    return df


def run(cfg: PullConfig, bbg: Bloomberg | None = None, use_cache: bool = True,
        out_dir: Path = OUT_DIR, verbose: bool = True,
        today: pd.Timestamp | None = None) -> dict[str, pd.DataFrame]:
    """Pull (or load from cache) and assemble. Returns table, flags, months, candidates."""
    say = print if verbose else (lambda *a, **k: None)
    end = cfg.end_ts
    today = pd.Timestamp(today) if today is not None else pd.Timestamp.today().normalize()
    cache = out_dir / "cache" / cfg.cache_key()
    bbg = bbg if bbg is not None else _LazyBloomberg()
    price_col = cfg.price_col

    # 1. Option months -> expiry, underlying future (bdp); stop early if Bloomberg lacks the tickers
    months_all = option_month_table(cfg)
    meta = _cached(cache / "option_months.parquet",
                   lambda: fetch_option_meta(bbg, cfg, months_all), use_cache)
    start = usable_start(cfg, months_all, meta, today)
    meta = meta[meta["expiry"] >= start]
    say(f"Option months with expiry >= {start.date()}: {len(meta)}")

    # 2. Underlying futures settlements + T-bill yield (one bdh)
    fut_tickers = sorted(meta["underlying"].unique())
    mkt_tickers = fut_tickers + [cfg.rate_ticker]
    mkt_fields = list(dict.fromkeys([cfg.price_field, "PX_LAST"]))
    mkt = _cached(cache / f"futures_{_list_hash(mkt_tickers + mkt_fields)}.parquet",
                  lambda: bbg.bdh(mkt_tickers, mkt_fields, start, end), use_cache)
    mkt = mkt[(mkt["date"] >= start) & (mkt["date"] <= end)]
    fut = (mkt[mkt["ticker"].isin(fut_tickers)]
           .pivot(index="date", columns="ticker", values=price_col).sort_index())
    rate = mkt.loc[mkt["ticker"] == cfg.rate_ticker].set_index("date")["px_last"].dropna()
    if rate.empty:
        print(f"WARNING: no {cfg.rate_ticker} history; ivol_settle uses a zero rate.")
    dates = fut.dropna(how="all").index
    if dates.empty:
        raise RuntimeError("No futures prices returned; cannot build the trading calendar.")
    say(f"Trading days {dates[0].date()} .. {dates[-1].date()}: {len(dates)}; futures: {fut.shape[1]}")

    # 3. Candidate option tickers over the pull window, then one bdh for all of them.
    #    The cache file is keyed on the ticker list, so a change in candidates forces a re-pull.
    window = pull_window(dates, meta, cfg.n_front)
    cands = candidate_tickers(cfg, window, meta, fut)
    opt_tickers = cands["ticker"].tolist()
    say(f"Candidate option tickers: {len(cands)} (grid would be "
        f"{2 * len(cfg.strikes) * window['label'].nunique()})")
    opt = _cached(cache / f"options_{_list_hash(opt_tickers + cfg.option_fields)}.parquet",
                  lambda: bbg.bdh(opt_tickers, cfg.option_fields, start, end), use_cache)
    opt = opt[(opt["date"] >= start) & (opt["date"] <= end)]
    say(f"Option tickers with a {cfg.price_field}: {opt.dropna(subset=[price_col])['ticker'].nunique()} / {len(cands)}")

    # 4. Listing dates -> front-N per day -> roll flags -> OTM table
    months = meta.join(listing_dates(opt, cands, price_col), how="inner")  # never priced -> never front
    flags = roll_flags(dates, months, cfg.n_front)
    front = front_months(dates, months, cfg.n_front)

    outside = front.merge(window, on=["date", "label"], how="left", indicator=True)
    outside = outside[outside["_merge"] == "left_only"]
    if len(outside):  # only possible if a standard month was not listed when expected
        print(f"WARNING: {len(outside)} (date, month) pairs are front-{cfg.n_front} but were outside "
              f"the pull window, so their strike set may be incomplete. First: "
              f"{outside.iloc[0][['date', 'label']].to_dict()}")

    table = build_otm_table(opt, cands, front, months, fut, flags, rate, cfg)
    return {"table": table, "flags": flags, "months": months, "candidates": cands,
            "start": start, "end": dates[-1]}


class _LazyBloomberg(Bloomberg):
    """Imports xbbg only when a request is actually needed (a fully cached run needs none)."""

    def __init__(self):
        self._inner: Bloomberg | None = None
        self.requests = []

    def _get(self) -> Bloomberg:
        if self._inner is None:
            self._inner = Bloomberg()
            self._inner.requests = self.requests
        return self._inner

    def bdp(self, tickers, flds):
        return self._get().bdp(tickers, flds)

    def bdh(self, tickers, flds, start, end):
        return self._get().bdh(tickers, flds, start, end)


def summarise(res: dict[str, pd.DataFrame], cfg: PullConfig) -> None:
    t, flags = res["table"], res["flags"]
    price_col = cfg.price_col
    print(f"\nRows: {len(t):,}   dates: {t['date'].nunique()}   contracts: {t['contract'].nunique()}")
    print(f"Roll days: {int(flags['roll_day'].sum())}   expiry days: {int(flags['expiry_day'].sum())}")
    n_per_day = t.groupby("date")["contract"].nunique().reindex(flags.index, fill_value=0)
    short = n_per_day[n_per_day < cfg.n_front]
    if len(short):
        print(f"Days with fewer than {cfg.n_front} contracts priced: {len(short)} "
              f"(e.g. {short.index[0].date()}: {short.iloc[0]})")
    zeros = int((t[price_col] == 0).sum())
    if zeros:
        print(f"Rows with {price_col} == 0: {zeros:,} ({zeros / len(t):.2%})")
    for c in [c.lower() for c in cfg.extra_fields] + ["ivol_settle"]:
        if c in t:
            print(f"{c}: {t[c].notna().mean():.1%} of rows filled")
    by_front = t.groupby(["front", "put_call"])["strike"].count().unstack()
    print("\nRows by front month and type:\n" + by_front.to_string())


def write_outputs(res: dict[str, pd.DataFrame], cfg: PullConfig, out_dir: Path = OUT_DIR) -> list[Path]:
    prefix = {"C": "corn"}.get(cfg.root.strip(), cfg.root.strip().lower())
    # named by the dates actually covered: usable_start() may have moved the start
    start = res.get("start", cfg.start_ts)
    tag = f"{start:%Y%m%d}_{cfg.end_ts:%Y%m%d}" + ("_serials" if cfg.include_serials else "")
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = [out_dir / f"{prefix}_otm_options_{tag}.parquet", out_dir / f"{prefix}_otm_options_{tag}.csv",
             out_dir / f"{prefix}_front_months_{tag}.csv", out_dir / f"{prefix}_option_months_{tag}.csv"]
    res["table"].to_parquet(paths[0], index=False)
    res["table"].to_csv(paths[1], index=False, date_format="%Y-%m-%d")
    res["flags"].to_csv(paths[2], date_format="%Y-%m-%d")
    res["months"].to_csv(paths[3], date_format="%Y-%m-%d")
    return paths


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--root", default="C", help="Bloomberg root (default C = CBOT corn)")
    p.add_argument("--start", default="2023-09-01")
    p.add_argument("--end", default=None, help="default: last business day before today")
    p.add_argument("--strike-min", type=float, default=300.0)
    p.add_argument("--strike-max", type=float, default=600.0)
    p.add_argument("--strike-step", type=float, default=5.0)
    p.add_argument("--n-front", type=int, default=6)
    p.add_argument("--include-serials", action="store_true",
                   help="count serial months (F G J M Q V X) toward the front N; default H K N U Z only")
    p.add_argument("--price-field", default="PX_SETTLE")
    p.add_argument("--extra-fields", default="OPEN_INT",
                   help="comma-separated option fields pulled in the same request")
    p.add_argument("--refresh", action="store_true", help="ignore the raw cache and re-pull")
    p.add_argument("--out-dir", type=Path, default=OUT_DIR)
    a = p.parse_args(argv)

    extra = tuple(f.strip().upper() for f in a.extra_fields.split(",") if f.strip())
    cfg = PullConfig(root=a.root, start=a.start, end=a.end, strike_min=a.strike_min,
                     strike_max=a.strike_max, strike_step=a.strike_step, n_front=a.n_front,
                     include_serials=a.include_serials, price_field=a.price_field.upper(),
                     extra_fields=extra)
    bbg = _LazyBloomberg()
    try:
        res = run(cfg, bbg=bbg, use_cache=not a.refresh, out_dir=a.out_dir)
    finally:
        reqs = ", ".join(f"{k}({n} tickers)" for k, n in bbg.requests) or "none (all from cache)"
        print(f"\nBloomberg requests: {len(bbg.requests)} -> {reqs}")
    summarise(res, cfg)
    for path in write_outputs(res, cfg, a.out_dir):
        print(f"wrote {path}")


if __name__ == "__main__":
    main()
